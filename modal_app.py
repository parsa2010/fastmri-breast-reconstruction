"""
Modal training app for the fastMRI Breast PKT model.

HDF5 input files and outputs (checkpoints, logs) all live in a Modal Volume.
Upload your data once before the first run — see instructions below.

Usage:
  modal run modal_app.py                                  # all experiments
  modal run modal_app.py --experiment pkt_mse_kl          # one experiment
  modal run modal_app.py --experiment all --epochs 50
  modal run modal_app.py --experiment pkt_mse_kl \\
      --resume-from checkpoints/pkt_mse_kl/epoch_0020.pt

Volume layout:
  /data/fastMRI_breast_*.h5              — HDF5 input files (upload once)
  /data/checkpoints/<experiment_name>/   — written by training
  /data/train_log_<experiment_name>.csv  — loss history
"""

# Added code to ignore Dynamo errors, non-issue
import torch._dynamo
torch._dynamo.config.suppress_errors = True
torch._dynamo.config.capture_scalar_outputs = True


import re
from pathlib import Path

import modal
import torch.nn.functional as F

import config
from model import PKTModelSmall, CVAEModel, UNet1d, PatchDiscriminator1d

# ── Loss functions ────────────────────────────────────────────────────────────

_KL_WARMUP_EPOCHS = 20


def _kl_beta(epoch):
    """Linear ramp from 0 → VAE_BETA over the first _KL_WARMUP_EPOCHS epochs.
    epoch=None (eval) uses full beta so the reported loss is comparable across runs."""
    if epoch is None:
        return config.VAE_BETA
    return config.VAE_BETA * min(1.0, epoch / _KL_WARMUP_EPOCHS)


def _loss_mse_kl(pred, tgt, mus, log_vars, *, epoch=None):
    # mu shape is (B, latent_dim) — global bottleneck, single .sum(-1)
    mse = F.mse_loss(pred, tgt)
    kl  = sum(
        -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(-1).mean()
        for mu, lv in zip(mus, log_vars)
    )
    return mse + _kl_beta(epoch) * kl


def _loss_mse_only(pred, tgt, mus, log_vars, *, epoch=None):
    return F.mse_loss(pred, tgt)


def _loss_cvae_kl(pred, tgt, mus, log_vars, *, epoch=None):
    # CVAE mu shape is (B, L) — one global latent per sample
    mse = F.mse_loss(pred, tgt)
    kl  = sum(
        -0.5 * (1 + lv - mu.pow(2) - lv.exp()).sum(-1).mean()
        for mu, lv in zip(mus, log_vars)
    )
    return mse + _kl_beta(epoch) * kl


# ── Experiment registry ───────────────────────────────────────────────────────
# Each entry: (model_factory, loss_fn, lr, epochs)
# To add a new architecture: implement it in model.py with forward returning
# (pred, mus, log_vars) — use empty lists for mus/log_vars if no VAE —
# then add one line here. No other files need to change.

EXPERIMENTS = {
    "pkt_small_mse_kl": (PKTModelSmall, _loss_mse_kl,   config.LR, config.EPOCHS),
    "cvae_mse_kl":      (CVAEModel,     _loss_cvae_kl,  config.LR, config.EPOCHS),
    "unet_mse":         (UNet1d,        _loss_mse_only, config.LR, config.EPOCHS),
    # k-space domain — identical architecture/loss, raw k-space input (no IFFT)
    "cvae_kspace":      (CVAEModel,     _loss_cvae_kl,  config.LR, config.EPOCHS),
}

# GAN experiments — use run_gan_training instead of run_training.
# Each entry: gen_factory, disc_factory, adv_weight, pretrain_epochs, lr, epochs
GAN_EXPERIMENTS = {
    "cgan_proj": {
        "gen_factory":     UNet1d,
        "disc_factory":    PatchDiscriminator1d,
        "adv_weight":      0.1,
        "pretrain_epochs": 20,
        "lr":              config.LR,
        "epochs":          config.EPOCHS,
    },
    # k-space domain counterpart — identical architecture/hyperparams, raw k-space input
    "cgan_kspace": {
        "gen_factory":     UNet1d,
        "disc_factory":    PatchDiscriminator1d,
        "adv_weight":      0.1,
        "pretrain_epochs": 20,
        "lr":              config.LR,
        "epochs":          config.EPOCHS,
    },
}

# Experiments that use raw k-space input (use_kspace=True in BreastProjectionDataset)
KSPACE_EXPERIMENTS = frozenset({"cgan_kspace", "cvae_kspace"})

# ── Configuration ─────────────────────────────────────────────────────────────

# Modal Volume that holds HDF5 input files and training outputs.
VOLUME_NAME = "fastmri-breast"

GPU_TYPE = "A10G:1"

# System RAM (MB). PKT model + larger batch sizes need more headroom than UNet.
MEMORY_MB = 32_768

# ── Image ─────────────────────────────────────────────────────────────────────

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "torchvision",
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
    .pip_install(
        "h5py",
        "numpy",
        "sigpy",
        "scikit-image",
        "matplotlib",
        "scipy",
    )
    .add_local_python_source("config", "dataset", "model", "train", "evaluate", "data_utils", "run_eval")
)

# ── Volume (outputs only) ─────────────────────────────────────────────────────

vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# ── App ───────────────────────────────────────────────────────────────────────

app = modal.App("fastmri-breast-pkt", image=image)

# ── Helpers ───────────────────────────────────────────────────────────────────

from data_utils import _patient_id, split_by_patient, write_manifest, resolve_test_files


# ── Training function ─────────────────────────────────────────────────────────

@app.function(
    gpu=GPU_TYPE,
    volumes={"/data": vol},
    timeout=86_400,
    memory=MEMORY_MB,
    retries=modal.Retries(max_retries=3, backoff_coefficient=1.0, initial_delay=5.0),
)
def train_experiment(
    experiment_name: str,
    resume_from: str | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    undersampling: str = "4x",
    max_train_files: int | None = None,
    max_val_files: int | None = None,
) -> None:
    """
    Train one experiment. Downloads HDF5 files from S3, trains, writes
    checkpoints and logs to the Modal Volume at /data.

    Args:
        experiment_name:  key in EXPERIMENTS dict (e.g. "pkt_mse_kl")
        resume_from:      path relative to /data for a checkpoint to resume from,
                          e.g. "checkpoints/pkt_mse_kl/epoch_0020.pt"
        epochs:           total epochs (overrides per-experiment default)
        batch_size:       per-GPU batch size (defaults to config.BATCH_SIZE = 16)
        undersampling:    "4x" (72/216 split) or "8x" (36/252 split)
        max_train_files:  cap on training files after 80/20 split (None = all)
        max_val_files:    cap on validation files after 80/20 split (None = all)
    """
    import torch
    from torch.utils.data import DataLoader

    import config
    from dataset import BreastProjectionDataset
    from train import run_training

    # ── Verify GPU ────────────────────────────────────────────────────────────
    assert torch.cuda.is_available(), "No GPU found — check Modal GPU config"
    device = torch.device("cuda")
    print(f"[{experiment_name}] GPU : {torch.cuda.get_device_name()}  "
          f"({torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB VRAM)")

    # ── Apply undersampling ───────────────────────────────────────────────────
    if undersampling not in config.UNDERSAMPLING:
        raise ValueError(
            f"Unknown undersampling '{undersampling}'. "
            f"Choose from: {list(config.UNDERSAMPLING)}"
        )
    n_input, n_target = config.UNDERSAMPLING[undersampling]
    config.N_INPUT_SPOKES  = n_input
    config.N_TARGET_SPOKES = n_target
    print(f"[{experiment_name}] Undersampling : {undersampling}  "
          f"({n_input} acquired / {n_target} predicted / {config.N_SPOKES} total)")

    # ── Look up experiment ────────────────────────────────────────────────────
    if experiment_name not in EXPERIMENTS and experiment_name not in GAN_EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment '{experiment_name}'. "
            f"Available: {list(EXPERIMENTS.keys()) + list(GAN_EXPERIMENTS.keys())}"
        )

    # ── Discover HDF5 files in the Volume ────────────────────────────────────
    data_dir = Path("/data")
    train_files, val_files, test_files = split_by_patient(
        data_dir,
        max_train_files=max_train_files,
        max_val_files=max_val_files,
    )

    if not train_files:
        raise RuntimeError(
            f"No fastMRI_breast_*.h5 files found under /data.\n"
            f"Upload your data once with:\n"
            f"  modal volume put {VOLUME_NAME} <local_extracted_dir>/ /\n"
        )

    print(f"[{experiment_name}] Train files : {len(train_files)}  "
          f"({len(set(_patient_id(f) for f in train_files))} patients)")
    print(f"[{experiment_name}] Val files   : {len(val_files)}  "
          f"({len(set(_patient_id(f) for f in val_files))} patients)")
    print(f"[{experiment_name}] Test files  : {len(test_files)}  "
          f"({len(set(_patient_id(f) for f in test_files))} patients) [held out]")

    # ── Write split manifest (once; guard preserves original split on resume) ─
    us_suffix     = f"_{undersampling}" if undersampling != "4x" else ""
    ckpt_dir_early = data_dir / "checkpoints" / f"{experiment_name}{us_suffix}"
    manifest_path = ckpt_dir_early / "split_manifest.json"
    if not manifest_path.exists():
        write_manifest(
            manifest_path, experiment_name, undersampling,
            train_files, val_files, test_files,
            max_train_files=max_train_files,
            max_val_files=max_val_files,
        )
        vol.commit()
        print(f"[{experiment_name}] Split manifest written → {manifest_path}")
    else:
        print(f"[{experiment_name}] Reusing existing split manifest at {manifest_path}")

    # ── Dataloaders ───────────────────────────────────────────────────────────
    # num_workers=0: projection cache lives in the main process so each file
    # is loaded only once. With multi-worker loading, each worker rebuilds the
    # cache independently (~2 GB/file), multiplying RAM usage by num_workers.
    # Projection caches are saved once to the Volume and mmap'd on all
    # subsequent runs, allowing num_workers > 0 without per-worker rebuilds.
    use_kspace = experiment_name in KSPACE_EXPERIMENTS
    cache_dir  = data_dir / ("kspace_cache" if use_kspace else "projection_cache")

    bs = batch_size or config.BATCH_SIZE

    train_loader = DataLoader(
        BreastProjectionDataset(train_files, cache_dir=cache_dir, use_kspace=use_kspace),
        batch_size=bs, shuffle=True,  num_workers=8,
        pin_memory=True, persistent_workers=True, prefetch_factor=8,
    )
    val_loader = DataLoader(
        BreastProjectionDataset(val_files, cache_dir=cache_dir, use_kspace=use_kspace),
        batch_size=bs, shuffle=False, num_workers=8,
        pin_memory=True, persistent_workers=True, prefetch_factor=8,
    )

    # ── Output paths in the Volume (isolated per experiment + undersampling) ──
    ckpt_dir = ckpt_dir_early
    log_path = data_dir / f"train_log_{experiment_name}{us_suffix}.csv"

    if resume_from:
        resume = data_dir / resume_from
    else:
        existing = sorted(ckpt_dir.glob("epoch_*.pt")) if ckpt_dir.exists() else []
        resume = existing[-1] if existing else None
        if resume:
            print(f"[{experiment_name}] Auto-resuming from {resume.name} (preemption recovery)")

    def _commit(ckpt_path: Path) -> None:
        vol.commit()
        print(f"[{experiment_name}] Volume committed — {ckpt_path.name} now downloadable", flush=True)

    # ── Train ─────────────────────────────────────────────────────────────────
    if experiment_name in GAN_EXPERIMENTS:
        from train import run_gan_training
        cfg     = GAN_EXPERIMENTS[experiment_name]
        gen     = torch.compile(cfg["gen_factory"]())
        disc    = torch.compile(cfg["disc_factory"]())
        history = run_gan_training(
            train_loader, val_loader,
            generator        = gen,
            discriminator    = disc,
            adv_weight       = cfg["adv_weight"],
            pretrain_epochs  = cfg["pretrain_epochs"],
            epochs           = epochs or cfg["epochs"],
            lr               = cfg["lr"],
            ckpt_dir         = ckpt_dir,
            log_path         = log_path,
            device           = device,
            resume_from      = resume,
            on_checkpoint    = _commit,
            ckpt_every       = 5,
        )
    else:
        model_factory, loss_fn, lr, n_epochs = EXPERIMENTS[experiment_name]
        model   = torch.compile(model_factory(), mode="reduce-overhead")
        # PKTModelSmall checkpoints are ~600 MB; save every 10 epochs (~3 GB total)
        # vs every 5 (~9 GB). UNet/CVAE are small enough that 5 is fine.
        ckpt_every = 10 if experiment_name.startswith("pkt") else 5
        history = run_training(
            train_loader, val_loader,
            model         = model,
            loss_fn       = loss_fn,
            epochs        = epochs or n_epochs,
            lr            = lr,
            ckpt_dir      = ckpt_dir,
            log_path      = log_path,
            device        = device,
            resume_from   = resume,
            on_checkpoint = _commit,
            ckpt_every    = ckpt_every,
        )

    final_train, final_val = history[-1]
    print(f"\n[{experiment_name}] Done. train={final_train:.6f}  val={final_val:.6f}")
    print(f"[{experiment_name}] Checkpoints : {ckpt_dir}")
    print(f"[{experiment_name}] Loss log    : {log_path}")


# ── Local entrypoint ──────────────────────────────────────────────────────────

@app.local_entrypoint()
def main(
    experiment: str = "all",
    resume_from: str = "",
    epochs: int = 0,
    batch_size: int = 0,
    undersampling: str = "4x",
    max_train_files: int = 0,
    max_val_files: int = 0,
) -> None:
    """
    Launch one or all experiments as parallel Modal jobs.

    Examples:
      modal run modal_app.py                                   # all experiments, 4x
      modal run modal_app.py --experiment pkt_mse_kl           # single experiment
      modal run modal_app.py --experiment all --epochs 50
      modal run modal_app.py --experiment all --undersampling 8x
      modal run modal_app.py --experiment pkt_mse_kl --max-train-files 10 --max-val-files 4
      modal run modal_app.py --experiment pkt_mse_kl \\
          --resume-from checkpoints/pkt_mse_kl/epoch_0020.pt
    """
    all_names = list(EXPERIMENTS.keys()) + list(GAN_EXPERIMENTS.keys())
    if experiment == "all":
        names = all_names
    elif experiment in all_names:
        names = [experiment]
    else:
        raise SystemExit(
            f"Unknown experiment '{experiment}'. "
            f"Available: {all_names}"
        )

    print(f"Launching {len(names)} experiment(s): {names}  [{undersampling}]")
    for name in names:
        train_experiment.spawn(
            name,
            resume_from or None,
            epochs or None,
            batch_size or None,
            undersampling,
            max_train_files or None,
            max_val_files or None,
        )
        print(f"  spawned {name}")


# ── Shared eval helpers ───────────────────────────────────────────────────────

def _eval_setup(undersampling: str, n_partitions: int):
    """Returns (device, h5_files, partition_indices, ckpt_dir) after mutating config."""
    import numpy as np
    import torch
    from pathlib import Path
    import config
    from data_utils import resolve_test_files

    n_acq, n_pred = config.UNDERSAMPLING[undersampling]
    config.N_INPUT_SPOKES  = n_acq
    config.N_TARGET_SPOKES = n_pred
    print(f"Undersampling: {undersampling}  ({n_acq} acquired + {n_pred} predicted)")

    manifest = next(
        (p for p in sorted(Path("/data/checkpoints").glob("*/split_manifest.json")) if p.exists()),
        None,
    )
    if manifest is None:
        raise FileNotFoundError("No split_manifest.json found under /data/checkpoints/")
    print(f"Manifest: {manifest}")

    h5_files = resolve_test_files(manifest, Path("/data"))
    if not h5_files:
        raise FileNotFoundError("No test HDF5 files resolved from manifest.")
    partition_indices = list(np.linspace(0, config.N_PARTITIONS - 1, n_partitions, dtype=int))
    print(f"Files: {len(h5_files)}  ×  {n_partitions} partitions = "
          f"{len(h5_files) * len(partition_indices)} samples")

    ckpt_dir = Path("/data/checkpoints_eval")
    return h5_files, partition_indices, ckpt_dir


# ── CPU eval: UNet / CVAE / cGAN ─────────────────────────────────────────────

@app.function(
    cpu=2,
    memory=MEMORY_MB,
    volumes={"/data": vol},
    timeout=7200,
)
def run_eval_cpu(undersampling: str = "4x", n_partitions: int = 9) -> dict:
    import torch
    from run_eval import load_model, _collect_records, _summarise

    h5_files, partition_indices, ckpt_dir = _eval_setup(undersampling, n_partitions)
    device = torch.device("cpu")

    model_specs = [
        ("unet", ckpt_dir / "unet_epoch_0075.pt"),
        ("cvae", ckpt_dir / "cvae_epoch_0075.pt"),
        ("cgan", ckpt_dir / "cgan_epoch_0075.pt"),
    ]
    label_map = {"unet": "U-Net", "cvae": "CVAE", "cgan": "cGAN"}

    results = {}
    zf_cache = None
    for name, ckpt_path in model_specs:
        print(f"\nLoading {name} ...")
        model = load_model(name, str(ckpt_path), device)
        model_records, zf_records = _collect_records(model, h5_files, partition_indices, device)
        if zf_cache is None:
            zf_cache = zf_records
        results[label_map[name]] = _summarise(model_records)

    results = {"Zero-filled": _summarise(zf_cache)} | results
    print("\nCPU eval done.")
    return results


# ── GPU eval: PKT ─────────────────────────────────────────────────────────────

@app.function(
    gpu="T4:1",
    memory=MEMORY_MB,
    volumes={"/data": vol},
    timeout=7200,
)
def run_eval_pkt(undersampling: str = "4x", n_partitions: int = 9) -> dict:
    import torch
    from run_eval import load_model, _collect_records, _summarise

    h5_files, partition_indices, ckpt_dir = _eval_setup(undersampling, n_partitions)
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name()}")

    print("\nLoading pkt_small ...")
    model = load_model("pkt_small", str(ckpt_dir / "pkt_small_epoch_0075.pt"), device)
    model_records, _ = _collect_records(model, h5_files, partition_indices, device)
    results = {"PKT": _summarise(model_records)}
    print("\nPKT eval done.")
    return results


# ── Orchestrator (runs server-side, survives local disconnect) ────────────────

@app.function(
    memory=512,
    volumes={"/data": vol},
    timeout=9600,
)
def run_eval_orchestrator(undersampling: str = "4x", n_partitions: int = 9) -> None:
    import json
    from pathlib import Path
    from run_eval import _plot_bar_chart

    print("Spawning CPU eval (UNet/CVAE/cGAN) and GPU eval (PKT) in parallel ...")
    cpu_call = run_eval_cpu.spawn(undersampling, n_partitions)
    pkt_call = run_eval_pkt.spawn(undersampling, n_partitions)

    cpu_results = cpu_call.get()
    pkt_results = pkt_call.get()
    results = cpu_results | pkt_results

    print("\n" + "=" * 68)
    print(f"Combined results  (mean ± SE)")
    print("=" * 68)
    print(f"{'Method':<14}  {'NMSE':>14}  {'PSNR':>14}  {'SSIM':>14}")
    print("-" * 68)
    for lbl, stats in results.items():
        row = [f"{stats[m]['mean']:6.4f}±{stats[m]['se']:.4f}" for m in ("nmse", "psnr", "ssim")]
        print(f"{lbl:<14}  {row[0]:>14}  {row[1]:>14}  {row[2]:>14}")
    print("=" * 68)

    tag = f"{undersampling}_epoch075"
    out_dir = Path("/data/results")
    fig_dir = Path("/data/figures")
    out_dir.mkdir(exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    with open(out_dir / f"{tag}_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    _plot_bar_chart(results, fig_dir / f"{tag}_comparison.png")
    vol.commit()
    print("Results committed to volume.")


# ── Local entrypoint ──────────────────────────────────────────────────────────

@app.local_entrypoint()
def eval_main(undersampling: str = "4x", n_partitions: int = 9) -> None:
    """
    Examples:
      modal run --detach modal_app.py::eval_main
      modal run --detach modal_app.py::eval_main --undersampling 8x
    """
    run_eval_orchestrator.spawn(undersampling, n_partitions)
    print("Eval job spawned — check Modal dashboard for progress.")
