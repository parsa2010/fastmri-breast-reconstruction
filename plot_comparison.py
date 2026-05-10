"""
Generate a publication-quality 2-row comparison figure.

Row 1: magnitude reconstructions  (Zero-filled | model1 | model2 | ... | Reference)
Row 2: absolute error maps        |recon − reference|, normalised the same way

PSNR / SSIM are printed in yellow on each reconstruction panel (matching the
style of the reference figure in the paper).

Usage
-----
# Minimal — one model:
python plot_comparison.py \
    --checkpoints unet:epoch_0050.pt \
    --h5-file fastMRI_breast_IDS_001_010/fastMRI_breast_001_1.h5 \
    --partition 40

# Multiple models (order preserved in figure):
python plot_comparison.py \
    --checkpoints unet:epoch_0050.pt cvae:epoch_cvae_0100.pt pkt_small:epoch_0100.pt \
    --h5-file fastMRI_breast_IDS_001_010/fastMRI_breast_001_1.h5 \
    --partition 40 \
    --output figures/comparison_p40.png

# Control error-map brightness (default: 3× the mean absolute error of ZF):
python plot_comparison.py ... --error-vmax 0.15
"""

import argparse
import numpy as np
import torch
import h5py
from pathlib import Path

import config
from evaluate import (
    reconstruct_partition,
    compute_metrics,
    golden_angle_traj,
    nufft_recon_sos,
)


# ── Model loading ─────────────────────────────────────────────────────────────

def _load_model(model_name: str, checkpoint_path: str, device: torch.device):
    from model import PKTModelSmall, CVAEModel, UNet1d

    registry = {
        "pkt_small": PKTModelSmall,
        "cvae":      CVAEModel,
        "unet":      UNet1d,
        "cgan":      UNet1d,   # cGAN generator shares UNet1d architecture
    }
    if model_name not in registry:
        raise ValueError(
            f"Unknown model '{model_name}'. Valid options: {list(registry)}"
        )
    model = registry[model_name]()
    ckpt  = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"]
    # Strip torch.compile prefix (_orig_mod.) if present
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval().to(device)
    print(f"  Loaded {model_name:10s} from {checkpoint_path}  "
          f"(epoch {ckpt.get('epoch', '?')})")
    return model


# ── Reconstruction helpers ────────────────────────────────────────────────────

def _reconstruct_zf(kspace_full: np.ndarray) -> np.ndarray:
    """Zero-filled reconstruction using the 72 acquired spokes."""
    coord_input = golden_angle_traj(config.N_INPUT_SPOKES)
    zf_mc = kspace_full[:config.N_INPUT_SPOKES, :, :].transpose(2, 0, 1)
    return nufft_recon_sos(zf_mc, coord_input)


def _reconstruct_ref(kspace_full: np.ndarray) -> np.ndarray:
    """Ground-truth reference using all 288 spokes."""
    coord_full = golden_angle_traj(config.N_SPOKES)
    ref_mc = kspace_full.transpose(2, 0, 1)
    return nufft_recon_sos(ref_mc, coord_full)


# ── Plotting ──────────────────────────────────────────────────────────────────

def _make_figure(
    panels: list[dict],   # each: {label, img, metrics_or_none}
    ref_img: np.ndarray,
    error_vmax: float | None,
    save_path: Path,
    dpi: int = 300,
) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    n_cols = len(panels)

    # Normalise everything by the 90th percentile of the reference image
    # (Gao et al. convention — same as compute_metrics).
    p90 = float(np.percentile(ref_img, 90)) + 1e-8

    ref_n   = ref_img / p90
    vmax_img = ref_n.max()   # shared vmax for all magnitude panels

    # Error maps: |recon_n − ref_n|
    error_imgs = []
    for p in panels:
        if p["img"] is p["_ref_img"]:   # reference column → zero error
            error_imgs.append(np.zeros_like(ref_n))
        else:
            error_imgs.append(np.abs(p["img"] / p90 - ref_n))

    # Default error vmax: 3× mean absolute error of the zero-filled image
    if error_vmax is None:
        zf_err = error_imgs[0]           # zero-filled is always first non-ref panel
        error_vmax = float(3.0 * zf_err.mean()) if zf_err.mean() > 0 else 0.1

    fig = plt.figure(figsize=(2.6 * n_cols, 5.6))
    gs  = gridspec.GridSpec(
        2, n_cols,
        figure=fig,
        hspace=0.04,
        wspace=0.03,
        left=0.01, right=0.99, top=0.88, bottom=0.02,
    )

    for col, (panel, err) in enumerate(zip(panels, error_imgs)):
        img_n = panel["img"] / p90

        # ── Row 0: magnitude reconstruction ──────────────────────────────────
        ax0 = fig.add_subplot(gs[0, col])
        ax0.imshow(img_n, cmap="gray", vmin=0, vmax=vmax_img, interpolation="nearest")
        ax0.axis("off")

        # Column header (bold, above top row)
        ax0.set_title(panel["label"], fontsize=9, fontweight="bold", pad=3)

        # Metrics in yellow (matches reference figure style)
        m = panel.get("metrics")
        if m is not None:
            txt = f"PSNR={m['psnr']:.2f}\nSSIM={m['ssim']:.2f}"
            ax0.text(
                0.03, 0.97, txt,
                transform=ax0.transAxes,
                fontsize=7.5, color="yellow",
                va="top", ha="left",
                fontfamily="monospace",
            )

        # ── Row 1: absolute error map ─────────────────────────────────────────
        ax1 = fig.add_subplot(gs[1, col])
        im  = ax1.imshow(
            err,
            cmap="hot",
            vmin=0,
            vmax=error_vmax,
            interpolation="nearest",
        )
        ax1.axis("off")

        # Add a thin colourbar to the last column's error panel only
        if col == n_cols - 1:
            divider = make_axes_locatable(ax1)
            cax     = divider.append_axes("right", size="4%", pad=0.04)
            cb      = fig.colorbar(im, cax=cax)
            cb.ax.tick_params(labelsize=6)
            cb.set_label("|error|", fontsize=7)

    # Row labels on the left edge
    fig.text(0.005, 0.72, "Reconstruction", va="center", rotation="vertical",
             fontsize=9, fontweight="bold")
    fig.text(0.005, 0.28, "|Error|", va="center", rotation="vertical",
             fontsize=9, fontweight="bold")

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved → {save_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Publication comparison figure: reconstructions + error maps."
    )
    parser.add_argument(
        "--checkpoints", nargs="+", required=True,
        metavar="NAME:PATH",
        help="One or more model:checkpoint pairs, e.g.  unet:epoch_0050.pt  cvae:epoch_cvae_0100.pt",
    )
    parser.add_argument(
        "--undersampling", default="4x", choices=["4x", "8x"],
        help="Undersampling factor (default 4x)",
    )
    parser.add_argument(
        "--h5-file",
        default="fastMRI_breast_IDS_001_010/fastMRI_breast_001_1.h5",
        help="HDF5 file to use (default: first file in standard data dir)",
    )
    parser.add_argument(
        "--partition", type=int, default=40,
        help="kz partition index 0-82 (default 40 ≈ centre slice)",
    )
    parser.add_argument(
        "--output", default="figures/comparison.png",
        help="Output PNG path (default: figures/comparison.png)",
    )
    parser.add_argument(
        "--error-vmax", type=float, default=None,
        help="Colour-scale upper limit for error maps (default: auto = 3× mean ZF error)",
    )
    parser.add_argument(
        "--dpi", type=int, default=300,
        help="Figure DPI (default 300)",
    )
    args = parser.parse_args()

    # Mutate config spoke split before any model is instantiated
    n_acq, n_pred = config.UNDERSAMPLING[args.undersampling]
    config.N_INPUT_SPOKES  = n_acq
    config.N_TARGET_SPOKES = n_pred
    print(f"Undersampling: {args.undersampling}  ({n_acq} acquired + {n_pred} predicted)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device     : {device}")
    print(f"HDF5 file  : {args.h5_file}  partition={args.partition}")

    # ── Parse checkpoints ────────────────────────────────────────────────────
    model_specs = []
    for spec in args.checkpoints:
        if ":" not in spec:
            parser.error(f"--checkpoints entries must be NAME:PATH, got: '{spec}'")
        name, path = spec.split(":", 1)
        model_specs.append((name, path))

    # ── Load k-space ─────────────────────────────────────────────────────────
    h5_path = Path(args.h5_file)
    print(f"Loading k-space ...")
    with h5py.File(h5_path, "r") as f:
        raw = f["kspace"][:, :, :, :, args.partition]   # (2, 288, 640, 16)
    kspace_p = (raw[0] + 1j * raw[1]).astype(np.complex64)   # (288, 640, 16)

    # ── Shared reconstructions (done once) ───────────────────────────────────
    print("Reconstructing reference and zero-filled ...")
    ref_img = _reconstruct_ref(kspace_p)
    zf_img  = _reconstruct_zf(kspace_p)
    zf_metrics = compute_metrics(zf_img, ref_img)

    # ── Build panel list ─────────────────────────────────────────────────────
    # Zero-filled is always first; Reference is always last.
    panels: list[dict] = [
        {
            "label":    "Zero-filled",
            "img":      zf_img,
            "metrics":  zf_metrics,
            "_ref_img": ref_img,   # sentinel — not ref column
        }
    ]

    # Load each model and reconstruct
    print("\nLoading models and reconstructing ...")
    label_map = {
        "unet":      "U-Net",
        "cgan":      "cGAN",
        "cvae":      "CVAE",
        "pkt_small": "PKT",
    }
    for name, ckpt_path in model_specs:
        model = _load_model(name, ckpt_path, device)
        _, model_img, _ = reconstruct_partition(model, kspace_p, device)
        m = compute_metrics(model_img, ref_img)
        print(f"  {name:10s}  PSNR={m['psnr']:.2f}  SSIM={m['ssim']:.4f}")
        panels.append({
            "label":    label_map.get(name, name.upper()),
            "img":      model_img,
            "metrics":  m,
            "_ref_img": ref_img,
        })

    # Reference column (no metrics annotation — it IS the reference)
    panels.append({
        "label":    "Reference",
        "img":      ref_img,
        "metrics":  None,
        "_ref_img": ref_img,
    })

    print(f"\nBuilding figure ({len(panels)} columns) ...")
    _make_figure(
        panels,
        ref_img=ref_img,
        error_vmax=args.error_vmax,
        save_path=Path(args.output),
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
