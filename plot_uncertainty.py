"""
Generate uncertainty maps and calibration metrics from a trained CVAE.

Two modes
---------
1. Single-slice  (--h5-file + --partition)
   Produces: overview figure, samples figure, uncertainty profile,
             4-panel overlay [ref | mean | uncertainty | error],
             calibration curve, per-slice .npy maps.

2. Calibration eval  (--data-dir)
   Loops over every H5 file in the directory for --n-partitions partitions
   each.  Produces: per-slice .npy maps, scalar CSV, aggregate calibration
   curve, and figures for --n-viz representative slices.

Undersampling
-------------
Pass --undersampling 4x (default) or 8x.  This mutates config before model
loading so that N_INPUT_SPOKES / N_TARGET_SPOKES are correct throughout.

Usage
-----
  # Single slice
  python plot_uncertainty.py \\
      --checkpoint epoch_0050.pt --model cvae \\
      --h5-file fastMRI_breast_IDS_001_010/fastMRI_breast_001_1.h5 \\
      --partition 40 --n-samples 50 --undersampling 4x --output-dir figures/

  # Calibration eval (test set)
  python plot_uncertainty.py \\
      --checkpoint epoch_0050.pt --model cvae \\
      --data-dir fastMRI_breast_IDS_001_010/ \\
      --n-partitions 10 --n-samples 50 --undersampling 8x --output-dir figures/
"""

import argparse
import csv
import numpy as np
import torch
import h5py
from pathlib import Path
from scipy.stats import spearmanr, pearsonr

import config
from evaluate import reconstruct_partition_samples, compute_metrics


# ── Helpers ───────────────────────────────────────────────────────────────────

def _apply_undersampling(label: str) -> None:
    """Mutate config spoke counts for the requested undersampling factor."""
    if label not in config.UNDERSAMPLING:
        raise ValueError(f"Unknown undersampling '{label}'. Choose from: {list(config.UNDERSAMPLING)}")
    n_in, n_tgt = config.UNDERSAMPLING[label]
    config.N_INPUT_SPOKES  = n_in
    config.N_TARGET_SPOKES = n_tgt
    print(f"Undersampling: {label}  ({n_in} acquired / {n_tgt} predicted)")


def _load_model(model_name: str, checkpoint_path: str, device: torch.device):
    from model import PKTModelSmall, CVAEModel, UNet1d

    registry = {"pkt_small": PKTModelSmall, "cvae": CVAEModel, "unet": UNet1d}
    if model_name not in registry:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(registry)}")

    model = registry[model_name]()
    ckpt  = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"]
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    print(f"Loaded {model_name} from {checkpoint_path}  (epoch {ckpt.get('epoch', '?')})")
    return model


def _norm(img: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Normalise image by 90th percentile of reference (Gao et al. convention)."""
    p90 = float(np.percentile(ref, 90)) + 1e-8
    return img / p90


def _breast_mask(ref_img: np.ndarray) -> np.ndarray:
    """Boolean mask: True where ref_img is likely breast tissue (not background).

    Uses a 5% of max threshold on the SOS magnitude image — background in
    radial MRI is near-zero, so this cleanly separates tissue from air.
    Excluding background is critical for calibration metrics: background voxels
    have near-zero uncertainty AND near-zero error, trivially inflating ρ.
    """
    return ref_img > (ref_img.max() * 0.05 + 1e-8)


# ── Calibration computation ───────────────────────────────────────────────────

def _compute_slice_calibration(
    mean_img: np.ndarray,
    std_img:  np.ndarray,
    ref_img:  np.ndarray,
    n_bins:   int = 20,
) -> dict:
    """
    Compute calibration metrics for one slice.

    Returns
    -------
    dict with keys:
        spearman_r, spearman_p, pearson_r : scalar floats
        err_img                           : (H, W) absolute error (normalised)
        bin_mean_u, bin_mean_e            : (n_bins,) arrays for calibration curve
    """
    p90    = float(np.percentile(ref_img, 90)) + 1e-8
    ref_n  = ref_img  / p90
    mean_n = mean_img / p90
    err_img = np.abs(mean_n - ref_n)

    mask   = _breast_mask(ref_img)
    u_flat = std_img[mask].ravel()
    e_flat = err_img[mask].ravel()

    r_sp, p_sp = spearmanr(u_flat, e_flat)
    r_pe, _    = pearsonr(u_flat, e_flat)

    # Calibration curve: bin voxels by uncertainty quantile, record mean error per bin
    quantile_edges = np.linspace(0, 100, n_bins + 1)
    bin_edges      = np.percentile(u_flat, quantile_edges)
    bin_mean_u, bin_mean_e = [], []
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        in_bin = (u_flat >= lo) & (u_flat < hi) if i < n_bins - 1 else (u_flat >= lo) & (u_flat <= hi)
        if in_bin.sum() > 0:
            bin_mean_u.append(float(u_flat[in_bin].mean()))
            bin_mean_e.append(float(e_flat[in_bin].mean()))

    return {
        "spearman_r": float(r_sp),
        "spearman_p": float(p_sp),
        "pearson_r":  float(r_pe),
        "err_img":    err_img,
        "bin_mean_u": np.array(bin_mean_u),
        "bin_mean_e": np.array(bin_mean_e),
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def _plot_overview(
    ref_img, zf_img, mean_img, std_img,
    metrics_mean: dict, metrics_zf: dict,
    model_name: str, partition: int,
    save_path: Path,
) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    p90      = float(np.percentile(ref_img, 90)) + 1e-8
    ref_n    = ref_img  / p90
    zf_n     = zf_img   / p90
    mean_n   = mean_img / p90
    vmax_img = ref_n.max()

    fig = plt.figure(figsize=(14, 4.5))
    gs  = gridspec.GridSpec(1, 4, figure=fig, wspace=0.04)

    panels = [
        (ref_n,  "Reference",   None),
        (zf_n,   f"Zero-filled\nNMSE={metrics_zf['nmse']:.4f}  SSIM={metrics_zf['ssim']:.3f}", None),
        (mean_n, f"{model_name.upper()} Mean\nNMSE={metrics_mean['nmse']:.4f}  SSIM={metrics_mean['ssim']:.3f}", None),
        (std_img / p90, "Uncertainty (σ)", "plasma"),
    ]

    for col, (img, title, cmap) in enumerate(panels):
        ax = fig.add_subplot(gs[col])
        if cmap is None:
            im = ax.imshow(img, cmap="gray", vmin=0, vmax=vmax_img, interpolation="nearest")
        else:
            im = ax.imshow(img, cmap=cmap, vmin=0, interpolation="nearest")
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.ax.tick_params(labelsize=7)
        ax.set_title(title, fontsize=9, pad=4)
        ax.axis("off")

    fig.suptitle(
        f"Partition {partition} — {model_name.upper()} uncertainty estimation",
        fontsize=11, y=1.01,
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved overview figure → {save_path}")


def _plot_overlay_with_error(
    ref_img:  np.ndarray,
    mean_img: np.ndarray,
    std_img:  np.ndarray,
    err_img:  np.ndarray,
    metrics:  dict,
    model_name: str,
    partition:  int,
    save_path:  Path,
) -> None:
    """4-panel figure: Reference | Mean recon | Uncertainty | Error."""
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec

    p90      = float(np.percentile(ref_img, 90)) + 1e-8
    ref_n    = ref_img  / p90
    mean_n   = mean_img / p90
    vmax_img = ref_n.max()

    fig = plt.figure(figsize=(14, 4.5))
    gs  = gridspec.GridSpec(1, 4, figure=fig, wspace=0.04)

    panels = [
        (ref_n,          "Reference",        "gray",   {"vmin": 0, "vmax": vmax_img}),
        (mean_n,         f"{model_name.upper()} Mean\n"
                         f"NMSE={metrics['nmse']:.4f}  SSIM={metrics['ssim']:.3f}",
                         "gray",   {"vmin": 0, "vmax": vmax_img}),
        (std_img / p90,  "Uncertainty (σ)",  "plasma", {}),
        (err_img,        "Abs. Error",        "hot",    {}),
    ]

    for col, (img, title, cmap, kwargs) in enumerate(panels):
        ax = fig.add_subplot(gs[col])
        im = ax.imshow(img, cmap=cmap, interpolation="nearest", **kwargs)
        if cmap != "gray":
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cb.ax.tick_params(labelsize=7)
        ax.set_title(title, fontsize=9, pad=4)
        ax.axis("off")

    fig.suptitle(
        f"Partition {partition} — {model_name.upper()} | Reference | Mean | Uncertainty | Error",
        fontsize=11, y=1.01,
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved overlay figure  → {save_path}")


def _plot_samples(
    ref_img, sample_imgs: np.ndarray,
    model_name: str, partition: int,
    save_path: Path,
    n_show: int = 8,
) -> None:
    import matplotlib.pyplot as plt

    n_show   = min(n_show, sample_imgs.shape[0])
    p90      = float(np.percentile(ref_img, 90)) + 1e-8
    vmax_img = (ref_img / p90).max()

    n_cols = n_show + 1
    fig, axes = plt.subplots(1, n_cols, figsize=(2.2 * n_cols, 2.8))

    axes[0].imshow(ref_img / p90, cmap="gray", vmin=0, vmax=vmax_img, interpolation="nearest")
    axes[0].set_title("Reference", fontsize=8)
    axes[0].axis("off")

    for i in range(n_show):
        axes[i + 1].imshow(
            sample_imgs[i] / p90, cmap="gray", vmin=0, vmax=vmax_img, interpolation="nearest"
        )
        axes[i + 1].set_title(f"Sample {i + 1}", fontsize=8)
        axes[i + 1].axis("off")

    fig.suptitle(
        f"Partition {partition} — {model_name.upper()} stochastic samples (n={sample_imgs.shape[0]})",
        fontsize=10, y=1.02,
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved samples figure → {save_path}")


def _plot_uncertainty_profile(
    std_img: np.ndarray,
    model_name: str, partition: int,
    save_path: Path,
) -> None:
    """Row-averaged uncertainty profile."""
    import matplotlib.pyplot as plt

    row_profile = std_img.mean(axis=1)

    fig, (ax_map, ax_prof) = plt.subplots(1, 2, figsize=(9, 3.5),
                                           gridspec_kw={"width_ratios": [1, 1]})

    im = ax_map.imshow(std_img, cmap="plasma", interpolation="nearest")
    fig.colorbar(im, ax=ax_map, fraction=0.046, pad=0.04).ax.tick_params(labelsize=7)
    ax_map.set_title("Uncertainty map (σ)", fontsize=10)
    ax_map.axis("off")

    ax_prof.plot(row_profile, np.arange(len(row_profile)), color="#e05c38", linewidth=1.2)
    ax_prof.invert_yaxis()
    ax_prof.set_xlabel("Mean σ per row", fontsize=9)
    ax_prof.set_ylabel("Row (image y)", fontsize=9)
    ax_prof.set_title("Row-averaged uncertainty", fontsize=10)
    ax_prof.grid(True, linewidth=0.4, alpha=0.5)

    fig.suptitle(f"Partition {partition} — {model_name.upper()}", fontsize=10, y=1.02)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved profile figure  → {save_path}")


def _plot_calibration_curve(
    bin_mean_u: np.ndarray,
    bin_mean_e: np.ndarray,
    spearman_r: float,
    save_path:  Path,
    title:      str = "",
) -> None:
    """
    Calibration curve: mean error per uncertainty quantile bin.
    A well-calibrated model produces a monotonically increasing curve.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(bin_mean_u, bin_mean_e, "o-", color="#2266aa", linewidth=1.5,
            markersize=4, label=f"Spearman ρ = {spearman_r:.3f}")
    ax.set_xlabel("Mean uncertainty (σ) per bin", fontsize=10)
    ax.set_ylabel("Mean absolute error per bin", fontsize=10)
    ax.set_title(title or "Calibration curve (uncertainty vs. error)", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, linewidth=0.4, alpha=0.5)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved calibration curve → {save_path}")


def _plot_aggregate_calibration_curve(
    all_bin_u: list[np.ndarray],
    all_bin_e: list[np.ndarray],
    all_spearman: list[float],
    model_name: str,
    undersampling: str,
    save_path: Path,
) -> None:
    """
    Aggregate calibration curve averaged over all test slices.
    Shaded region = ±1 std across slices.
    """
    import matplotlib.pyplot as plt

    # Align bins (some slices may return fewer bins if sparse); use min length
    min_len = min(len(b) for b in all_bin_u)
    u_mat   = np.array([b[:min_len] for b in all_bin_u])  # (n_slices, n_bins)
    e_mat   = np.array([b[:min_len] for b in all_bin_e])

    u_mean  = u_mat.mean(axis=0)
    e_mean  = e_mat.mean(axis=0)
    e_std   = e_mat.std(axis=0)

    sp_mean = float(np.mean(all_spearman))
    sp_std  = float(np.std(all_spearman))

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.fill_between(u_mean, e_mean - e_std, e_mean + e_std, alpha=0.25, color="#2266aa")
    ax.plot(u_mean, e_mean, "o-", color="#2266aa", linewidth=1.5, markersize=4,
            label=f"Spearman ρ = {sp_mean:.3f} ± {sp_std:.3f}  (n={len(all_spearman)} slices)")
    ax.set_xlabel("Mean uncertainty (σ) per bin", fontsize=10)
    ax.set_ylabel("Mean absolute error per bin", fontsize=10)
    ax.set_title(
        f"{model_name.upper()} calibration — {undersampling} undersampling\n"
        f"mean ± std over test set",
        fontsize=10,
    )
    ax.legend(fontsize=8)
    ax.grid(True, linewidth=0.4, alpha=0.5)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved aggregate calibration → {save_path}")


# ── Calibration eval loop ─────────────────────────────────────────────────────

def run_calibration_eval(
    model:          torch.nn.Module,
    h5_paths:       list[Path],
    partition_indices: list[int],
    device:         torch.device,
    n_samples:      int,
    output_dir:     Path,
    model_name:     str,
    undersampling:  str,
    n_viz:          int = 3,
) -> None:
    """
    Loop over h5_paths × partition_indices, compute per-slice uncertainty
    calibration metrics, and write:
      - uncertainty_maps/<slice_id>_U.npy  and  _E.npy
      - calibration_<undersampling>.csv
      - figures/aggregate_calibration_<undersampling>.png
      - figures for the first n_viz slices
    """
    maps_dir = output_dir / "uncertainty_maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    fig_dir  = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / f"calibration_{undersampling}.csv"
    csv_fields = ["slice_id", "spearman_r", "spearman_p", "pearson_r", "undersampling"]

    all_spearman: list[float] = []
    all_bin_u:    list[np.ndarray] = []
    all_bin_e:    list[np.ndarray] = []
    viz_count     = 0
    rows:         list[dict] = []

    with open(csv_path, "w", newline="") as csvf:
        writer = csv.DictWriter(csvf, fieldnames=csv_fields)
        writer.writeheader()

        for h5_path in h5_paths:
            print(f"\nFile: {h5_path.name}")
            with h5py.File(h5_path, "r") as f:
                raw = f["kspace"][:]
            kspace_all = (raw[0] + 1j * raw[1]).astype(np.complex64)

            for p in partition_indices:
                slice_id = f"{h5_path.stem}_p{p:03d}"
                print(f"  partition {p:3d}  ({slice_id})", end="  ", flush=True)

                kspace_p = kspace_all[:, :, :, p]

                results  = reconstruct_partition_samples(
                    model, kspace_p, device, n_samples=n_samples
                )
                ref_img  = results["ref_img"]
                mean_img = results["mean_img"]
                std_img  = results["std_img"]
                samples  = results["sample_imgs"]

                cal = _compute_slice_calibration(mean_img, std_img, ref_img)
                metrics = compute_metrics(mean_img, ref_img)

                print(f"ρ={cal['spearman_r']:.4f}  "
                      f"NMSE={metrics['nmse']:.4f}  SSIM={metrics['ssim']:.4f}")

                # Save U and E maps
                np.save(maps_dir / f"{slice_id}_U.npy", std_img.astype(np.float32))
                np.save(maps_dir / f"{slice_id}_E.npy", cal["err_img"].astype(np.float32))

                # CSV row
                row = {
                    "slice_id":    slice_id,
                    "spearman_r":  f"{cal['spearman_r']:.6f}",
                    "spearman_p":  f"{cal['spearman_p']:.6e}",
                    "pearson_r":   f"{cal['pearson_r']:.6f}",
                    "undersampling": undersampling,
                }
                writer.writerow(row)
                rows.append(row)
                csvf.flush()

                all_spearman.append(cal["spearman_r"])
                all_bin_u.append(cal["bin_mean_u"])
                all_bin_e.append(cal["bin_mean_e"])

                # Per-slice visualisation for first n_viz slices
                if viz_count < n_viz:
                    tag = f"{model_name}_{undersampling}_{slice_id}"
                    _plot_overlay_with_error(
                        ref_img, mean_img, std_img, cal["err_img"],
                        metrics, model_name, p,
                        save_path=fig_dir / f"{tag}_overlay.png",
                    )
                    _plot_calibration_curve(
                        cal["bin_mean_u"], cal["bin_mean_e"],
                        cal["spearman_r"],
                        save_path=fig_dir / f"{tag}_cal_curve.png",
                        title=f"{slice_id} — calibration ({undersampling})",
                    )
                    _plot_samples(
                        ref_img, samples, model_name, p,
                        save_path=fig_dir / f"{tag}_samples.png",
                    )
                    viz_count += 1

    print(f"\nCalibration results ({undersampling}, {len(all_spearman)} slices):")
    print(f"  Spearman ρ  mean={np.mean(all_spearman):.4f}  "
          f"std={np.std(all_spearman):.4f}  "
          f"min={np.min(all_spearman):.4f}  max={np.max(all_spearman):.4f}")
    print(f"  CSV → {csv_path}")

    _plot_aggregate_calibration_curve(
        all_bin_u, all_bin_e, all_spearman,
        model_name=model_name,
        undersampling=undersampling,
        save_path=fig_dir / f"aggregate_calibration_{undersampling}.png",
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="CVAE uncertainty maps and calibration evaluation"
    )
    parser.add_argument("--checkpoint",     required=True)
    parser.add_argument("--model",          required=True,
                        help="cvae | unet | pkt_small")
    parser.add_argument("--undersampling",  default="4x",
                        help="4x (default) or 8x")
    # Single-slice mode
    parser.add_argument("--h5-file",
                        help="HDF5 file to evaluate (single-slice mode)")
    parser.add_argument("--partition",      type=int, default=40,
                        help="kz partition index (0-82, default 40 = approx centre)")
    # Calibration eval mode
    parser.add_argument("--data-dir",
                        help="Directory of HDF5 files (calibration eval mode)")
    parser.add_argument("--manifest",
                        help="split_manifest.json to restrict calibration eval to test-set files only")
    parser.add_argument("--n-partitions",   type=int, default=None,
                        help="Partitions per file for calibration eval (default: all 83)")
    parser.add_argument("--n-viz",          type=int, default=3,
                        help="Number of slices to visualise in calibration eval (default 3)")
    # Shared
    parser.add_argument("--n-samples",      type=int, default=50,
                        help="MC samples per slice (default 50)")
    parser.add_argument("--n-show",         type=int, default=8,
                        help="Samples to show in sample-grid figure (default 8)")
    parser.add_argument("--output-dir",     default="figures",
                        help="Root output directory (default: figures/)")
    args = parser.parse_args()

    # Apply undersampling before model instantiation
    _apply_undersampling(args.undersampling)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device  : {device}")
    print(f"Samples : {args.n_samples}")

    model   = _load_model(args.model, args.checkpoint, device)
    out_dir = Path(args.output_dir)

    # ── Calibration eval mode ─────────────────────────────────────────────────
    if args.data_dir:
        data_dir = Path(args.data_dir)
        if args.manifest:
            from data_utils import resolve_test_files
            h5_paths = sorted(resolve_test_files(Path(args.manifest), data_dir))
            print(f"Using {len(h5_paths)} test-set HDF5 file(s) from manifest")
        else:
            h5_paths = sorted(data_dir.glob("*.h5"))
        if not h5_paths:
            raise FileNotFoundError(f"No .h5 files found in {args.data_dir}")
        print(f"Found {len(h5_paths)} HDF5 file(s) in {args.data_dir}")

        n_p = args.n_partitions if args.n_partitions else config.N_PARTITIONS
        partitions = list(range(n_p))

        run_calibration_eval(
            model=model,
            h5_paths=h5_paths,
            partition_indices=partitions,
            device=device,
            n_samples=args.n_samples,
            output_dir=out_dir,
            model_name=args.model,
            undersampling=args.undersampling,
            n_viz=args.n_viz,
        )
        return

    # ── Single-slice mode ─────────────────────────────────────────────────────
    if not args.h5_file:
        parser.error("Provide either --h5-file (single-slice) or --data-dir (calibration eval)")

    h5_path = Path(args.h5_file)
    print(f"Loading : {h5_path.name}  partition={args.partition}")
    with h5py.File(h5_path, "r") as f:
        raw = f["kspace"][:, :, :, :, args.partition]  # (2, 288, 640, 16)
    kspace_p = (raw[0] + 1j * raw[1]).astype(np.complex64)

    print(f"Running {args.n_samples} MC samples ...")
    results = reconstruct_partition_samples(
        model, kspace_p, device, n_samples=args.n_samples
    )

    ref_img  = results["ref_img"]
    zf_img   = results["zf_img"]
    mean_img = results["mean_img"]
    std_img  = results["std_img"]
    samples  = results["sample_imgs"]

    metrics_mean = compute_metrics(mean_img, ref_img)
    metrics_zf   = compute_metrics(zf_img,   ref_img)
    cal          = _compute_slice_calibration(mean_img, std_img, ref_img)

    print(f"\nMetrics (mean reconstruction):")
    print(f"  NMSE={metrics_mean['nmse']:.4f}  PSNR={metrics_mean['psnr']:.2f}  SSIM={metrics_mean['ssim']:.4f}")
    print(f"Metrics (zero-filled):")
    print(f"  NMSE={metrics_zf['nmse']:.4f}   PSNR={metrics_zf['psnr']:.2f}   SSIM={metrics_zf['ssim']:.4f}")
    print(f"\nUncertainty stats:")
    print(f"  std mean={std_img.mean():.4f}  max={std_img.max():.4f}  "
          f"p95={np.percentile(std_img, 95):.4f}")
    print(f"\nCalibration:")
    print(f"  Spearman ρ={cal['spearman_r']:.4f}  p={cal['spearman_p']:.3e}  "
          f"Pearson r={cal['pearson_r']:.4f}")

    tag = f"{args.model}_{args.undersampling}_p{args.partition}"

    _plot_overview(
        ref_img, zf_img, mean_img, std_img,
        metrics_mean, metrics_zf,
        args.model, args.partition,
        save_path=out_dir / f"{tag}_overview.png",
    )
    _plot_overlay_with_error(
        ref_img, mean_img, std_img, cal["err_img"],
        metrics_mean, args.model, args.partition,
        save_path=out_dir / f"{tag}_overlay.png",
    )
    _plot_samples(
        ref_img, samples, args.model, args.partition,
        save_path=out_dir / f"{tag}_samples.png",
        n_show=args.n_show,
    )
    _plot_uncertainty_profile(
        std_img, args.model, args.partition,
        save_path=out_dir / f"{tag}_profile.png",
    )
    _plot_calibration_curve(
        cal["bin_mean_u"], cal["bin_mean_e"],
        cal["spearman_r"],
        save_path=out_dir / f"{tag}_cal_curve.png",
        title=f"Partition {args.partition} — calibration ({args.undersampling})",
    )

    # Save numpy arrays
    slice_id = f"{h5_path.stem}_p{args.partition:03d}"
    maps_dir = out_dir / "uncertainty_maps"
    maps_dir.mkdir(parents=True, exist_ok=True)
    np.save(maps_dir / f"{slice_id}_U.npy", std_img.astype(np.float32))
    np.save(maps_dir / f"{slice_id}_E.npy", cal["err_img"].astype(np.float32))

    np_out = out_dir / f"{tag}_arrays.npz"
    np.savez_compressed(
        np_out,
        ref_img=ref_img, zf_img=zf_img, mean_img=mean_img,
        std_img=std_img, sample_imgs=samples, err_img=cal["err_img"],
    )
    print(f"Saved arrays         → {np_out}")
    print(f"Saved uncertainty map → {maps_dir / (slice_id + '_U.npy')}")
    print(f"Saved error map       → {maps_dir / (slice_id + '_E.npy')}")
    print(f"\nAll outputs in {out_dir}/")


if __name__ == "__main__":
    main()
