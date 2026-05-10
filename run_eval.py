"""
Evaluate one or more model checkpoints and compare against zero-filled baseline.

Usage
-----
# Single model (original-style):
python run_eval.py --checkpoints unet:epoch_0050.pt --model unet

# Multiple models — bar-chart comparison saved automatically:
python run_eval.py \
    --checkpoints unet:epoch_0050.pt cvae:epoch_0100.pt pkt_small:epoch_0100.pt \
    --data-dir fastMRI_breast_IDS_001_010 \
    --n-partitions 9 --n-files 2 \
    --output-json results/metrics.json \
    --output-plot figures/metrics_comparison.png
"""

import argparse
import json
import numpy as np
import torch
import h5py
from pathlib import Path

import config
from data_utils import resolve_val_files, resolve_test_files
from evaluate import reconstruct_partition, compute_metrics


# ── Model loading ──────────────────────────────────────────────────────────────

def load_model(model_name: str, checkpoint_path: str, device: torch.device):
    from model import PKTModel, PKTModelSmall, CVAEModel, UNet1d

    registry = {
        "pkt":         PKTModel,
        "pkt_small":   PKTModelSmall,
        "cvae":        CVAEModel,
        "unet":        UNet1d,
        "cgan":        UNet1d,
    }
    if model_name not in registry:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(registry)}")

    model = registry[model_name]()
    ckpt  = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt["model_state_dict"]
    # Strip torch.compile prefix if checkpoint was saved from a compiled model
    if any(k.startswith("_orig_mod.") for k in state):
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval().to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Loaded {model_name:10s} from {checkpoint_path}  "
          f"(epoch {ckpt.get('epoch', '?')}, {n_params/1e6:.1f}M params)")
    return model


# ── Per-partition evaluation ───────────────────────────────────────────────────

def _collect_records(model, h5_files, partition_indices, device):
    """Return list of per-partition metric dicts for model and zero-filled."""
    model_records, zf_records = [], []
    for h5_path in h5_files:
        with h5py.File(h5_path, "r") as f:
            raw = f["kspace"][:]
        kspace_all = (raw[0] + 1j * raw[1]).astype("complex64")
        for p in partition_indices:
            kspace_p = kspace_all[:, :, :, p]
            ref_img, model_img, zf_img = reconstruct_partition(model, kspace_p, device)
            model_records.append(compute_metrics(model_img, ref_img))
            zf_records.append(compute_metrics(zf_img, ref_img))
    return model_records, zf_records


def _summarise(records):
    """Return {metric: {mean, se}} for a list of per-sample metric dicts."""
    out = {}
    for key in ("nmse", "psnr", "ssim"):
        vals = np.array([r[key] for r in records], dtype=float)
        out[key] = {
            "mean": float(vals.mean()),
            "se":   float(vals.std(ddof=1) / np.sqrt(len(vals))),
        }
    return out


# ── Bar-chart figure ───────────────────────────────────────────────────────────

def _plot_bar_chart(results: dict, save_path: Path, dpi: int = 150) -> None:
    """
    results: {method_label: {metric: {mean, se}}}
    Produces one subplot per metric (NMSE, PSNR, SSIM) with ±1 SE error bars.
    """
    import matplotlib.pyplot as plt

    metrics   = ["nmse", "psnr", "ssim"]
    titles    = ["NMSE (↓)", "PSNR dB (↑)", "SSIM (↑)"]
    labels    = list(results.keys())
    x         = np.arange(len(labels))
    bar_width = 0.55

    fig, axes = plt.subplots(1, 3, figsize=(4.5 * 3, 4.2))

    for ax, metric, title in zip(axes, metrics, titles):
        means = [results[lbl][metric]["mean"] for lbl in labels]
        ses   = [results[lbl][metric]["se"]   for lbl in labels]

        bars = ax.bar(x, means, bar_width, yerr=ses, capsize=4,
                      color="steelblue", edgecolor="white", linewidth=0.6,
                      error_kw={"elinewidth": 1.2, "ecolor": "black"})

        # Value labels above each bar
        for bar, m, s in zip(bars, means, ses):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + s + 0.002 * abs(bar.get_height()),
                f"{m:.3f}", ha="center", va="bottom", fontsize=8,
            )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
        ax.set_ylabel(metric.upper(), fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)

    fig.suptitle("Reconstruction metrics  (mean ± 1 SE)", fontsize=12, y=1.01)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Bar chart saved → {save_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate and compare model checkpoints."
    )
    parser.add_argument(
        "--checkpoints", nargs="+", required=True,
        metavar="NAME:PATH",
        help="One or more model:checkpoint pairs, e.g.  unet:epoch_0050.pt",
    )
    parser.add_argument("--undersampling", default="4x", choices=["4x", "8x"],
                        help="Undersampling factor (default 4x)")
    parser.add_argument("--data-dir",     default="fastMRI_breast_IDS_001_010")
    parser.add_argument("--n-partitions", type=int, default=9,
                        help="Partitions per file (default 9)")
    parser.add_argument("--n-files",      type=int, default=2,
                        help="Number of HDF5 files (default 2)")
    parser.add_argument("--val-split",    action="store_true",
                        help="Use the held-out 20%% val patients (same split as training)")
    parser.add_argument("--test-split",   action="store_true",
                        help="Use the held-out test patients (train-pool files excluded by "
                             "--max-train-files cap; never seen during training or early stopping). "
                             "Requires --manifest.")
    parser.add_argument("--manifest",     default=None,
                        help="Path to split_manifest.json saved during training. "
                             "Required for --test-split; optional fallback for --val-split. "
                             "Example: checkpoints/unet_mse/split_manifest.json")
    parser.add_argument("--output-json",  default=None,
                        help="Save per-method summary to this JSON file")
    parser.add_argument("--output-plot",  default="figures/metrics_comparison.png",
                        help="Save bar-chart figure here (default: figures/metrics_comparison.png)")
    parser.add_argument("--dpi",          type=int, default=150)
    args = parser.parse_args()

    # Mutate config spoke split before any model is instantiated
    n_acq, n_pred = config.UNDERSAMPLING[args.undersampling]
    config.N_INPUT_SPOKES  = n_acq
    config.N_TARGET_SPOKES = n_pred
    print(f"Undersampling: {args.undersampling}  ({n_acq} acquired + {n_pred} predicted)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    # Parse name:path pairs
    model_specs = []
    for spec in args.checkpoints:
        if ":" not in spec:
            parser.error(f"--checkpoints entries must be NAME:PATH, got: '{spec}'")
        name, path = spec.split(":", 1)
        model_specs.append((name, path))

    # Resolve files and partitions
    data_dir = Path(args.data_dir)
    manifest_path = Path(args.manifest) if args.manifest else None
    if args.test_split and args.val_split:
        parser.error("--test-split and --val-split are mutually exclusive")
    elif args.test_split:
        h5_files = resolve_test_files(manifest_path, data_dir)
    elif args.val_split:
        h5_files = resolve_val_files(manifest_path, data_dir, max_val_files=args.n_files)
    else:
        h5_files = sorted(data_dir.glob("fastMRI_breast_*.h5"))[: args.n_files]
    if not h5_files:
        raise FileNotFoundError(f"No HDF5 files in {data_dir}")
    partition_indices = list(
        np.linspace(0, config.N_PARTITIONS - 1, args.n_partitions, dtype=int)
    )
    n_samples = len(h5_files) * len(partition_indices)
    print(f"Files      : {len(h5_files)}  ×  {len(partition_indices)} partitions = {n_samples} samples\n")

    # results dict preserves insertion order: Zero-filled first, then models
    results = {}
    zf_records_cache = None   # zero-filled is identical for every model

    label_map = {
        "unet":      "U-Net",
        "cgan":      "cGAN",
        "cvae":      "CVAE",
        "pkt_small": "PKT",
        "pkt":       "PKT",
    }

    for name, ckpt_path in model_specs:
        print(f"Loading {name} ...")
        model = load_model(name, ckpt_path, device)
        model_records, zf_records = _collect_records(
            model, h5_files, partition_indices, device
        )
        if zf_records_cache is None:
            zf_records_cache = zf_records

        display_label = label_map.get(name, name.upper())
        results[display_label] = _summarise(model_records)

    # Add zero-filled baseline (computed during the first model's pass)
    results = {"Zero-filled": _summarise(zf_records_cache)} | results

    # Print table
    print("\n" + "=" * 68)
    print(f"Results — {n_samples} samples  (mean ± SE)")
    print("=" * 68)
    print(f"{'Method':<14}  {'NMSE':>14}  {'PSNR':>14}  {'SSIM':>14}")
    print("-" * 68)
    for lbl, stats in results.items():
        row = []
        for m in ("nmse", "psnr", "ssim"):
            row.append(f"{stats[m]['mean']:6.4f}±{stats[m]['se']:.4f}")
        print(f"{lbl:<14}  {row[0]:>14}  {row[1]:>14}  {row[2]:>14}")
    print("=" * 68)

    # Save JSON
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"JSON saved → {out_path}")

    # Bar chart
    _plot_bar_chart(results, Path(args.output_plot), dpi=args.dpi)


if __name__ == "__main__":
    main()
