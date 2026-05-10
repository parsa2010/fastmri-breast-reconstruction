"""
Evaluate PKT reconstruction against a zero-filled baseline.

Pipeline for one partition (all 16 coils combined via SOS):

  For PKT:
    acquired spokes (72) ──────────────────────────────────────────┐
                                                                    ├─ NUFFT → image
    acquired spokes → projections → PKT model → predicted ks (216) ┘

  For zero-filled baseline:
    acquired spokes (72) only → NUFFT → image

  Reference:
    all 288 ground-truth spokes → NUFFT → image

Metrics (Gao et al. convention): images normalized by 90th-percentile of
reference before computing NMSE, PSNR, SSIM.

Note: AR inference on CPU is slow (~10 min/partition for 16 coils). Run on GPU.
"""

import h5py
import numpy as np
import sigpy as sp
import torch
from pathlib import Path
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

import config
from model import PKTModel

# Golden angle: 180° / φ where φ = (1+√5)/2  →  ≈ 111.25°  (GRASP convention)
_GOLDEN_ANGLE = np.pi / ((1 + np.sqrt(5)) / 2)


# ── Trajectory ────────────────────────────────────────────────────────────────

def golden_angle_traj(n_spokes: int, n_readout: int = config.N_READOUT,
                      matrix: int = config.MATRIX) -> np.ndarray:
    """
    Golden-angle radial trajectory.

    Returns (n_spokes, n_readout, 2) float32 array of (kx, ky) coordinates
    normalized to [-matrix/2, matrix/2] as expected by SigPy's nufft_adjoint.
    The readout is 2× oversampled: 640 samples spanning the [-160, 160] range
    for a 320×320 output image.
    """
    r = np.linspace(-matrix / 2, matrix / 2, n_readout, dtype=np.float32)
    angles = (np.arange(n_spokes, dtype=np.float32) * _GOLDEN_ANGLE)
    coord = np.stack(
        [np.outer(np.cos(angles), r),   # kx: (n_spokes, n_readout)
         np.outer(np.sin(angles), r)],  # ky: (n_spokes, n_readout)
        axis=-1,
    )  # (n_spokes, n_readout, 2)
    return coord


# ── K-space ↔ projection conversion ──────────────────────────────────────────

def kspace_to_proj(kspace_spokes: np.ndarray) -> np.ndarray:
    """
    IFFT each spoke along readout, then concatenate real and imaginary parts.

    kspace_spokes: (n_spokes, N_READOUT) complex
    Returns:       (PROJ_LEN, n_spokes) float32  — same layout as model I/O
    """
    proj = np.fft.ifft(kspace_spokes, axis=1)              # (n_spokes, N_READOUT)
    flat = np.concatenate([proj.real, proj.imag], axis=1)  # (n_spokes, PROJ_LEN)
    return flat.T.astype(np.float32)                       # (PROJ_LEN, n_spokes)


def proj_to_kspace(pred_proj: np.ndarray) -> np.ndarray:
    """
    Inverse of kspace_to_proj: FFT each spoke along readout.

    pred_proj: (PROJ_LEN, n_spokes) float32
    Returns:   (n_spokes, N_READOUT) complex64
    """
    half = config.N_READOUT
    proj_c = pred_proj[:half, :] + 1j * pred_proj[half:, :]  # (N_READOUT, n_spokes)
    kspace = np.fft.fft(proj_c, axis=0)                       # (N_READOUT, n_spokes)
    return kspace.T.astype(np.complex64)                      # (n_spokes, N_READOUT)


# ── NUFFT reconstruction ──────────────────────────────────────────────────────

def nufft_recon_sos(kspace_mc: np.ndarray, coord: np.ndarray) -> np.ndarray:
    """
    Adjoint NUFFT per coil, then sum-of-squares combination.

    No density compensation is applied so that all methods (PKT, zero-filled,
    reference) are compared on equal footing.

    kspace_mc: (N_COILS, n_spokes, N_READOUT) complex64
    coord:     (n_spokes, N_READOUT, 2)        float32
    Returns:   (MATRIX, MATRIX)                float32 magnitude image
    """
    matrix = config.MATRIX
    sos_sq = np.zeros((matrix, matrix), dtype=np.float64)
    for c in range(kspace_mc.shape[0]):
        img_c = sp.nufft_adjoint(kspace_mc[c], coord, oshape=(matrix, matrix))
        sos_sq += np.abs(img_c) ** 2
    return np.sqrt(sos_sq).astype(np.float32)


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    """
    NMSE, PSNR, SSIM (Gao et al. convention).

    Both images are normalized by the 90th percentile of `ref` before
    metric computation. pred and ref must be non-negative magnitude images.
    """
    eps = 1e-8
    p90 = float(np.percentile(ref, 90)) + eps
    pred_n = pred / p90
    ref_n  = ref  / p90

    nmse = float(np.sum((pred_n - ref_n) ** 2) / (np.sum(ref_n ** 2) + eps))

    data_range = float(ref_n.max() - ref_n.min()) + eps
    mse        = float(np.mean((pred_n - ref_n) ** 2)) + eps
    psnr       = float(10.0 * np.log10(data_range ** 2 / mse))

    ssim = float(structural_similarity(pred_n, ref_n, data_range=data_range))

    return {"nmse": nmse, "psnr": psnr, "ssim": ssim}


# ── Reconstruction pipeline ───────────────────────────────────────────────────

def reconstruct_partition(
    model: PKTModel,
    kspace_full: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run PKT + baselines for one partition across all 16 coils.

    Args:
        kspace_full: (N_SPOKES, N_READOUT, N_COILS) complex64
        device:      torch device for the model

    Returns:
        ref_img: (MATRIX, MATRIX)  all 288 GT spokes → NUFFT
        pkt_img: (MATRIX, MATRIX)  72 acquired + 216 PKT-predicted → NUFFT
        zf_img:  (MATRIX, MATRIX)  72 acquired spokes only → NUFFT (zero-filled)
    """
    coord_full  = golden_angle_traj(config.N_SPOKES)
    coord_input = golden_angle_traj(config.N_INPUT_SPOKES)

    # Will hold the PKT k-space: starts as a copy of GT, then target spokes replaced
    kspace_pkt = kspace_full.copy()

    model.eval()
    with torch.no_grad():
        for c in range(config.N_COILS):
            # Build input projections for this coil from the 72 acquired spokes
            inp_np = kspace_to_proj(kspace_full[:config.N_INPUT_SPOKES, :, c])
            # inp_np: (PROJ_LEN, 72)

            # Add evaluation noise at fixed SNR (input only — reference stays clean)
            if config.NOISE_SNR_RANGE_DB is not None:
                signal_rms = float(np.sqrt(np.mean(inp_np ** 2))) + 1e-8
                noise_std  = signal_rms / (10 ** (config.EVAL_NOISE_SNR_DB / 20.0))
                inp_np     = inp_np + (noise_std * np.random.randn(*inp_np.shape)).astype(np.float32)

            # Apply the same per-sample normalisation used in dataset.__getitem__
            scale = float(np.sqrt(np.mean(inp_np ** 2))) + 1e-8
            inp_t = torch.from_numpy(inp_np / scale).unsqueeze(0).to(device)
            # inp_t: (1, PROJ_LEN, 72)

            # Auto-regressive inference: no target passed
            pred_t, _, _ = model(inp_t)     # (1, PROJ_LEN, 216)
            # Denormalise predictions back to original k-space scale
            pred_np = pred_t.squeeze(0).cpu().numpy() * scale  # (PROJ_LEN, 216)

            # Convert predicted projections → k-space and store
            kspace_pkt[config.N_INPUT_SPOKES:, :, c] = proj_to_kspace(pred_np)

    # Reshape to (N_COILS, n_spokes, N_READOUT) for NUFFT
    ref_mc = kspace_full.transpose(2, 0, 1)                              # (16, 288, 640)
    pkt_mc = kspace_pkt.transpose(2, 0, 1)                               # (16, 288, 640)
    zf_mc  = kspace_full[:config.N_INPUT_SPOKES, :, :].transpose(2, 0, 1)  # (16, 72, 640)

    ref_img = nufft_recon_sos(ref_mc, coord_full)
    pkt_img = nufft_recon_sos(pkt_mc, coord_full)
    zf_img  = nufft_recon_sos(zf_mc,  coord_input)

    return ref_img, pkt_img, zf_img



def reconstruct_partition_kspace(
    model: torch.nn.Module,
    kspace_full: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run a raw-k-space model + baselines for one partition across all 16 coils.

    The model receives raw k-space (real||imag) of the acquired spokes and
    predicts the raw k-space of the missing spokes directly — no IFFT/FFT
    projection conversion is applied.

    Args / returns: identical contract to reconstruct_partition.
    """
    coord_full  = golden_angle_traj(config.N_SPOKES)
    coord_input = golden_angle_traj(config.N_INPUT_SPOKES)

    kspace_pred = kspace_full.copy()

    model.eval()
    with torch.no_grad():
        for c in range(config.N_COILS):
            ks_inp = kspace_full[:config.N_INPUT_SPOKES, :, c]   # (N_INPUT, N_READOUT) complex

            # Concatenate real+imag along readout → (PROJ_LEN, N_INPUT_SPOKES)
            inp_np = np.concatenate(
                [ks_inp.real, ks_inp.imag], axis=1
            ).T.astype(np.float32)

            if config.NOISE_SNR_RANGE_DB is not None:
                rms       = float(np.sqrt(np.mean(inp_np ** 2))) + 1e-8
                noise_std = rms / (10 ** (config.EVAL_NOISE_SNR_DB / 20.0))
                inp_np    = inp_np + (noise_std * np.random.randn(*inp_np.shape)).astype(np.float32)

            scale  = float(np.sqrt(np.mean(inp_np ** 2))) + 1e-8
            inp_t  = torch.from_numpy(inp_np / scale).unsqueeze(0).to(device)
            # inp_t: (1, PROJ_LEN, N_INPUT_SPOKES)

            pred_t, _, _ = model(inp_t)   # (1, PROJ_LEN, N_TARGET_SPOKES)
            pred_np      = pred_t.squeeze(0).cpu().numpy() * scale

            # Decode real+imag back to complex k-space
            half     = config.N_READOUT
            pred_ks  = (pred_np[:half, :] + 1j * pred_np[half:, :]).T  # (N_TARGET, N_READOUT)
            kspace_pred[config.N_INPUT_SPOKES:, :, c] = pred_ks.astype(np.complex64)

    ref_mc = kspace_full.transpose(2, 0, 1)
    prd_mc = kspace_pred.transpose(2, 0, 1)
    zf_mc  = kspace_full[:config.N_INPUT_SPOKES, :, :].transpose(2, 0, 1)

    ref_img = nufft_recon_sos(ref_mc, coord_full)
    prd_img = nufft_recon_sos(prd_mc, coord_full)
    zf_img  = nufft_recon_sos(zf_mc,  coord_input)

    return ref_img, prd_img, zf_img


def evaluate_file(
    model: PKTModel,
    h5_path: str | Path,
    partition_indices: list[int],
    device: torch.device,
    kspace_domain: bool = False,
) -> dict:
    """
    Evaluate over a list of partition indices from one HDF5 file.

    Returns averaged metrics dict:
        {
          "model":       {nmse, psnr, ssim},
          "zero_filled": {nmse, psnr, ssim},
        }
    """
    h5_path = Path(h5_path)
    print(f"\nEvaluating {h5_path.name}  "
          f"({len(partition_indices)} partitions, device={device})")

    with h5py.File(h5_path, "r") as f:
        raw = f["kspace"][:]  # (2, 288, 640, 16, 83) — load once

    kspace_all = (raw[0] + 1j * raw[1]).astype(np.complex64)
    # shape: (N_SPOKES, N_READOUT, N_COILS, N_PARTITIONS)

    model_records, zf_records = [], []

    recon_fn = reconstruct_partition_kspace if kspace_domain else reconstruct_partition

    for p in partition_indices:
        kspace_p = kspace_all[:, :, :, p]  # (288, 640, 16)

        ref_img, model_img, zf_img = recon_fn(model, kspace_p, device)

        model_m = compute_metrics(model_img, ref_img)
        zf_m    = compute_metrics(zf_img,    ref_img)
        model_records.append(model_m)
        zf_records.append(zf_m)

        print(
            f"  p={p:3d}  "
            f"Model nmse={model_m['nmse']:.4f} psnr={model_m['psnr']:.2f} ssim={model_m['ssim']:.4f}"
            f"  |  "
            f"ZF    nmse={zf_m['nmse']:.4f}   psnr={zf_m['psnr']:.2f}   ssim={zf_m['ssim']:.4f}"
        )

    def _mean(records, key):
        return float(np.mean([r[key] for r in records]))

    return {
        "model":       {k: _mean(model_records, k) for k in ("nmse", "psnr", "ssim")},
        "zero_filled": {k: _mean(zf_records,    k) for k in ("nmse", "psnr", "ssim")},
    }


# ── Uncertainty estimation ────────────────────────────────────────────────────

def reconstruct_partition_samples(
    model: torch.nn.Module,
    kspace_full: np.ndarray,
    device: torch.device,
    n_samples: int = 20,
) -> dict:
    """
    Run model inference n_samples times on the same partition.

    For stochastic models (CVAE): each call samples a different latent z,
    producing n_samples distinct reconstructions. The per-pixel std is the
    aleatoric uncertainty map.

    For deterministic models (UNet, PKTSmall): all samples are identical and
    std_img will be ~0 everywhere.

    Args:
        model:       trained model
        kspace_full: (N_SPOKES, N_READOUT, N_COILS) complex64
        device:      torch device
        n_samples:   number of stochastic samples (default 20)

    Returns dict with:
        ref_img:     (MATRIX, MATRIX) ground-truth reconstruction
        zf_img:      (MATRIX, MATRIX) zero-filled baseline
        mean_img:    (MATRIX, MATRIX) mean image across samples
        std_img:     (MATRIX, MATRIX) per-pixel std — the uncertainty map
        sample_imgs: (n_samples, MATRIX, MATRIX) all individual reconstructions
    """
    coord_full  = golden_angle_traj(config.N_SPOKES)
    coord_input = golden_angle_traj(config.N_INPUT_SPOKES)

    # Reference and ZF computed once — not repeated per sample
    ref_mc  = kspace_full.transpose(2, 0, 1)
    zf_mc   = kspace_full[:config.N_INPUT_SPOKES, :, :].transpose(2, 0, 1)
    ref_img = nufft_recon_sos(ref_mc,  coord_full)
    zf_img  = nufft_recon_sos(zf_mc,   coord_input)

    # kspace_samples[s]: full k-space for sample s (acquired spokes shared, targets differ)
    kspace_samples = np.tile(kspace_full[np.newaxis], (n_samples, 1, 1, 1))
    # shape: (n_samples, N_SPOKES, N_READOUT, N_COILS)

    model.eval()
    with torch.no_grad():
        for c in range(config.N_COILS):
            inp_np = kspace_to_proj(kspace_full[:config.N_INPUT_SPOKES, :, c])

            if config.NOISE_SNR_RANGE_DB is not None:
                signal_rms = float(np.sqrt(np.mean(inp_np ** 2))) + 1e-8
                noise_std  = signal_rms / (10 ** (config.EVAL_NOISE_SNR_DB / 20.0))
                inp_np     = inp_np + (noise_std * np.random.randn(*inp_np.shape)).astype(np.float32)

            scale = float(np.sqrt(np.mean(inp_np ** 2))) + 1e-8
            # One batched forward pass — CVAE draws a fresh z for each item in the batch
            inp_t  = torch.from_numpy(inp_np / scale).unsqueeze(0).expand(n_samples, -1, -1).contiguous().to(device)
            pred_t, _, _ = model(inp_t)                      # (n_samples, PROJ_LEN, N_TARGET_SPOKES)
            pred_np = pred_t.cpu().numpy() * scale           # (n_samples, PROJ_LEN, N_TARGET_SPOKES)

            # Vectorised proj→kspace over all samples at once
            half   = config.N_READOUT
            proj_c = pred_np[:, :half, :] + 1j * pred_np[:, half:, :]   # (n_samples, N_READOUT, N_TARGET_SPOKES)
            ks     = np.fft.fft(proj_c, axis=1).transpose(0, 2, 1).astype(np.complex64)
            # ks: (n_samples, N_TARGET_SPOKES, N_READOUT)
            kspace_samples[:, config.N_INPUT_SPOKES:, :, c] = ks

    # NUFFT per sample — sequential, but ref/ZF overhead is now gone
    sample_imgs = []
    for s in range(n_samples):
        mc = kspace_samples[s].transpose(2, 0, 1)   # (N_COILS, N_SPOKES, N_READOUT)
        sample_imgs.append(nufft_recon_sos(mc, coord_full))

    sample_arr = np.stack(sample_imgs)   # (n_samples, MATRIX, MATRIX)

    return {
        "ref_img":     ref_img,
        "zf_img":      zf_img,
        "mean_img":    sample_arr.mean(axis=0),
        "std_img":     sample_arr.std(axis=0),
        "sample_imgs": sample_arr,
    }


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import math

    print("=" * 65)
    print("evaluate.py smoke test")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── 1. golden_angle_traj ─────────────────────────────────────────────────
    coord288 = golden_angle_traj(config.N_SPOKES)
    coord72  = golden_angle_traj(config.N_INPUT_SPOKES)
    assert coord288.shape == (288, 640, 2), coord288.shape
    assert coord72.shape  == ( 72, 640, 2), coord72.shape
    assert np.abs(coord288).max() <= config.MATRIX / 2 + 1e-4, "coords out of range"
    print(f"[OK] golden_angle_traj  full={coord288.shape}  input={coord72.shape}")

    # ── 2. proj_to_kspace round-trip ─────────────────────────────────────────
    rng = np.random.default_rng(0)
    ks_gt = (rng.standard_normal((288, 640)) +
             1j * rng.standard_normal((288, 640))).astype(np.complex64)
    proj  = kspace_to_proj(ks_gt)          # (1280, 288)
    ks_rt = proj_to_kspace(proj)           # (288, 640)
    rt_err = np.abs(ks_rt - ks_gt).max()
    assert rt_err < 1e-4, f"round-trip error too large: {rt_err}"
    assert proj.shape == (config.PROJ_LEN, 288)
    assert ks_rt.shape == (288, config.N_READOUT)
    print(f"[OK] kspace ↔ proj round-trip  max_err={rt_err:.2e}")

    # ── 3. nufft_recon_sos ───────────────────────────────────────────────────
    dummy_ks = (rng.standard_normal((config.N_COILS, 72, config.N_READOUT)) +
                1j * rng.standard_normal((config.N_COILS, 72, config.N_READOUT))
                ).astype(np.complex64)
    img_test = nufft_recon_sos(dummy_ks, coord72)
    assert img_test.shape == (config.MATRIX, config.MATRIX), img_test.shape
    assert np.isfinite(img_test).all(), "NaN/Inf in NUFFT output"
    print(f"[OK] nufft_recon_sos  output={img_test.shape}  range=[{img_test.min():.2f}, {img_test.max():.2f}]")

    # ── 4. compute_metrics ───────────────────────────────────────────────────
    ref_dummy  = np.abs(rng.standard_normal((config.MATRIX, config.MATRIX)).astype(np.float32))
    pred_dummy = ref_dummy + 0.1 * rng.standard_normal(ref_dummy.shape).astype(np.float32)
    m = compute_metrics(pred_dummy, ref_dummy)
    assert set(m.keys()) == {"nmse", "psnr", "ssim"}, m.keys()
    assert all(math.isfinite(v) for v in m.values()), m
    assert 0 < m["ssim"] <= 1.0, f"SSIM out of range: {m['ssim']}"
    assert m["psnr"] > 0, f"PSNR non-positive: {m['psnr']}"

    perfect = compute_metrics(ref_dummy, ref_dummy)
    assert perfect["nmse"] < 1e-10,  f"perfect NMSE should be ~0: {perfect['nmse']}"
    assert perfect["ssim"] > 0.9999, f"perfect SSIM should be ~1: {perfect['ssim']}"
    print(f"[OK] compute_metrics  noisy: nmse={m['nmse']:.4f}  psnr={m['psnr']:.2f}  ssim={m['ssim']:.4f}")
    print(f"                      perfect: nmse={perfect['nmse']:.2e}  ssim={perfect['ssim']:.6f}")

    # ── 5. Full pipeline with mock model (avoids slow AR on CPU) ─────────────
    print("\n[5] Full pipeline (mock model, 1 partition, 2 coils) ...")

    class _MockModel(torch.nn.Module):
        """Returns zeros for all predicted spokes — tests pipeline shapes."""
        def forward(self, inp, tgt=None):
            B = inp.shape[0]
            return torch.zeros(B, config.PROJ_LEN, config.N_TARGET_SPOKES), [], []

    mock_model = _MockModel().to(device)

    # Load one partition from data/sample/
    sample_files = sorted(Path(config.SAMPLE_DIR).glob("*.h5"))
    assert len(sample_files) == 1, f"Expected 1 file in {config.SAMPLE_DIR}"

    with h5py.File(sample_files[0], "r") as f:
        raw = f["kspace"][:, :, :, :, 32]  # partition 32 (center), all coils
    kspace_p = (raw[0] + 1j * raw[1]).astype(np.complex64)  # (288, 640, 16)

    # Use only 2 coils to keep the test fast
    kspace_2c = kspace_p[:, :, :2]   # (288, 640, 2)

    # Monkey-patch N_COILS locally for this call
    _orig_coils = config.N_COILS
    config.N_COILS = 2
    ref_img, pkt_img, zf_img = reconstruct_partition(mock_model, kspace_2c, device)
    config.N_COILS = _orig_coils

    assert ref_img.shape == (config.MATRIX, config.MATRIX), ref_img.shape
    assert pkt_img.shape == (config.MATRIX, config.MATRIX), pkt_img.shape
    assert zf_img.shape  == (config.MATRIX, config.MATRIX), zf_img.shape
    assert np.isfinite(ref_img).all() and np.isfinite(pkt_img).all()

    pkt_m = compute_metrics(pkt_img, ref_img)
    zf_m  = compute_metrics(zf_img,  ref_img)

    print(f"  ref_img  shape={ref_img.shape}  range=[{ref_img.min():.2f}, {ref_img.max():.2f}]")
    print(f"  pkt_img  shape={pkt_img.shape}  nmse={pkt_m['nmse']:.4f}  psnr={pkt_m['psnr']:.2f}  ssim={pkt_m['ssim']:.4f}")
    print(f"  zf_img   shape={zf_img.shape}   nmse={zf_m['nmse']:.4f}   psnr={zf_m['psnr']:.2f}   ssim={zf_m['ssim']:.4f}")

    assert all(math.isfinite(v) for v in pkt_m.values()), f"non-finite PKT metrics: {pkt_m}"
    assert all(math.isfinite(v) for v in zf_m.values()),  f"non-finite ZF  metrics: {zf_m}"
    print("[OK] full pipeline shapes and metrics are finite")

    print("\nAll smoke checks passed.")
