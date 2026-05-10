"""
Training loop for the PKT model on fastMRI Breast projection data.

Checkpoints are saved every epoch to `ckpt_dir` (a Modal Volume path for real runs,
a local directory for the smoke test). Training and validation losses are appended
to a CSV log file at `log_path`.
"""

import csv
import math
from datetime import datetime
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import config


# ── Default loss (MSE only — used when no loss_fn is passed) ─────────────────

def _default_loss(
    pred: torch.Tensor,
    tgt: torch.Tensor,
    mus: list[torch.Tensor],
    log_vars: list[torch.Tensor],
) -> torch.Tensor:
    return F.mse_loss(pred, tgt)


# ── Per-epoch functions ───────────────────────────────────────────────────────

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_fn: Callable,
    scaler: torch.cuda.amp.GradScaler,
    epoch: int = 1,
) -> float:
    model.train()
    total = 0.0
    for batch in loader:
        inp = batch["input"].to(device)   # (B, 1280, 72)
        tgt = batch["target"].to(device)  # (B, 1280, 216)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred, mus, log_vars = model(inp, tgt)
        # Compute loss in float32 to avoid bfloat16 underflow on small values
        loss = loss_fn(pred.float(), tgt.float(), mus, log_vars, epoch=epoch)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item()
    return total / len(loader)


@torch.no_grad()
def eval_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: Callable,
) -> tuple[float, float]:
    """Returns (avg_loss, avg_nmse). NMSE = MSE / mean(tgt²); 1.0 = zero-predictor baseline."""
    model.eval()
    total_loss = 0.0
    total_nmse = 0.0
    for batch in loader:
        inp = batch["input"].to(device)
        tgt = batch["target"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            pred, mus, log_vars = model(inp, tgt)
        pred_f = pred.float()
        tgt_f  = tgt.float()
        total_loss += loss_fn(pred_f, tgt_f, mus, log_vars, epoch=None).item()
        mse  = F.mse_loss(pred_f, tgt_f).item()
        denom = tgt_f.pow(2).mean().item()
        total_nmse += mse / denom if denom > 0 else float("nan")
    n = len(loader)
    return total_loss / n, total_nmse / n


# ── Checkpoint / log helpers ──────────────────────────────────────────────────

def save_checkpoint(
    ckpt_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    train_loss: float,
    val_loss: float,
) -> Path:
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"epoch_{epoch:04d}.pt"
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
        },
        path,
    )
    return path


def save_checkpoint_gan(
    ckpt_dir: Path,
    generator: nn.Module,
    discriminator: nn.Module,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    epoch: int,
    train_g_loss: float,
    val_loss: float,
) -> Path:
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"epoch_{epoch:04d}.pt"
    torch.save(
        {
            "epoch":                    epoch,
            "generator_state_dict":     generator.state_dict(),
            "discriminator_state_dict": discriminator.state_dict(),
            "optimizer_g_state_dict":   opt_g.state_dict(),
            "optimizer_d_state_dict":   opt_d.state_dict(),
            "train_loss":               train_g_loss,
            "val_loss":                 val_loss,
            # alias so run_eval.py can load GAN checkpoints without changes
            "model_state_dict":         generator.state_dict(),
        },
        path,
    )
    return path


def append_log(log_path: Path, epoch: int, train_loss: float, val_loss: float) -> None:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow(["epoch", "train_loss", "val_loss", "timestamp"])
        w.writerow([epoch, f"{train_loss:.8f}", f"{val_loss:.8f}",
                    datetime.now().isoformat()])


# ── Main training loop ────────────────────────────────────────────────────────

def run_training(
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    model: nn.Module | None = None,
    loss_fn: Callable | None = None,
    on_checkpoint: Callable[[Path], None] | None = None,
    epochs: int = config.EPOCHS,
    lr: float = config.LR,
    ckpt_dir: Path,
    log_path: Path,
    device: torch.device | None = None,
    resume_from: Path | None = None,
    ckpt_every: int = 25,
    patience: int = 10,
    min_delta: float = 0.001,
) -> list[tuple[float, float]]:
    """
    Train a model and save checkpoints + loss log.

    Args:
        train_loader: DataLoader for training data
        val_loader:   DataLoader for validation data
        model:        model instance; defaults to PKTModel() if None
        loss_fn:      (pred, tgt, mus, log_vars) -> Tensor; defaults to MSE if None
        epochs:       number of epochs to train
        lr:           Adam learning rate
        ckpt_dir:     directory for checkpoint .pt files (Modal Volume path in production)
        log_path:     CSV file for loss history (Modal Volume path in production)
        device:       auto-detected if None
        resume_from:  optional .pt checkpoint to resume from
        ckpt_every:   save a checkpoint every N epochs and always on the final epoch.
                      Default 25 — full PKT checkpoints are ~6 GB each, so every-epoch
                      saving would consume ~600 GB over 100 epochs.

    Returns:
        history: list of (train_loss, val_loss) per epoch
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model is None:
        from model import PKTModel
        model = PKTModel()
    if loss_fn is None:
        loss_fn = _default_loss

    model = model.to(device)

    print(f"Device     : {device}")
    print(f"Epochs     : {epochs}  |  lr : {lr}")
    print(f"Ckpt every : {ckpt_every} epochs")
    print(f"Ckpts      : {ckpt_dir}")
    print(f"Log        : {log_path}")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9
    )
    # GradScaler is a no-op on CPU; enabled only for CUDA AMP
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    start_epoch = 1
    if resume_from is not None:
        ckpt = torch.load(resume_from, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from {resume_from}  (epoch {ckpt['epoch']})")

    history: list[tuple[float, float]] = []
    final_epoch = start_epoch + epochs - 1

    best_nmse    = float("inf")
    no_improve   = 0

    for epoch in range(start_epoch, start_epoch + epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, loss_fn, scaler, epoch=epoch)
        val_loss, val_nmse = eval_one_epoch(model, val_loader, device, loss_fn)

        # After the 2nd epoch of a fresh run, validate training is healthy
        history.append((train_loss, val_loss))
        if len(history) == 2 and start_epoch == 1:
            if not (math.isfinite(train_loss) and math.isfinite(val_loss)):
                raise RuntimeError(
                    f"Non-finite loss at epoch {epoch}: "
                    f"train={train_loss}  val={val_loss}"
                )
            if train_loss >= history[0][0]:
                raise RuntimeError(
                    f"Train loss did not decrease after 2 epochs "
                    f"({history[0][0]:.6e} → {train_loss:.6e}). "
                    f"Check learning rate, data, and model."
                )
            print("  [2-epoch check passed — loss is decreasing]", flush=True)

        append_log(log_path, epoch, train_loss, val_loss)

        # Save checkpoint every ckpt_every epochs and always on the final epoch
        if epoch % ckpt_every == 0 or epoch == final_epoch:
            ckpt_path = save_checkpoint(ckpt_dir, model, optimizer, epoch, train_loss, val_loss)
            ckpt_str  = ckpt_path.name
            if on_checkpoint is not None:
                on_checkpoint(ckpt_path)
        else:
            ckpt_str  = "-"

        print(
            f"epoch {epoch:4d}  "
            f"train={train_loss:.4e}  val={val_loss:.4e}  "
            f"val_nmse={val_nmse:.4f}  ckpt={ckpt_str}",
            flush=True,
        )

        # Early stopping on val_nmse
        if val_nmse < best_nmse - min_delta:
            best_nmse  = val_nmse
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(
                    f"  [early stop at epoch {epoch} — "
                    f"val_nmse has not improved by >{min_delta} for {patience} epochs]",
                    flush=True,
                )
                break

    return history


# ── GAN training ─────────────────────────────────────────────────────────────

def train_one_epoch_gan(
    generator: nn.Module,
    discriminator: nn.Module,
    loader: DataLoader,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    device: torch.device,
    scaler_g: torch.amp.GradScaler,
    scaler_d: torch.amp.GradScaler,
    adv_weight: float,
    adversarial: bool,
) -> tuple[float, float]:
    """One training epoch. Returns (avg_g_loss, avg_d_loss)."""
    generator.train()
    discriminator.train()

    total_g = 0.0
    total_d = 0.0
    amp_on   = device.type == "cuda"

    for batch in loader:
        inp = batch["input"].to(device)   # (B, 1280, 72)
        tgt = batch["target"].to(device)  # (B, 1280, 216)

        # ── Generator forward (shared for both G and D steps) ─────────────
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            pred, _, _ = generator(inp, tgt)

        if adversarial:
            # ── Discriminator step ─────────────────────────────────────────
            opt_d.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                d_real = discriminator(inp, tgt)
                d_fake = discriminator(inp, pred.detach())
            # LSGAN loss: MSE toward 1 for real, 0 for fake
            d_loss = 0.5 * (
                F.mse_loss(d_real.float(), torch.ones_like(d_real.float())) +
                F.mse_loss(d_fake.float(), torch.zeros_like(d_fake.float()))
            )
            scaler_d.scale(d_loss).backward()
            scaler_d.step(opt_d)
            scaler_d.update()
            total_d += d_loss.item()

            # ── Generator adversarial step ─────────────────────────────────
            opt_g.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
                d_fake_g = discriminator(inp, pred)
            g_adv  = F.mse_loss(d_fake_g.float(), torch.ones_like(d_fake_g.float()))
            g_loss = (
                F.mse_loss(pred.float(), tgt.float()) +
                adv_weight * g_adv
            )
        else:
            # ── Pretrain: MSE only ─────────────────────────────────────────
            opt_g.zero_grad()
            g_loss = F.mse_loss(pred.float(), tgt.float())

        scaler_g.scale(g_loss).backward()
        scaler_g.step(opt_g)
        scaler_g.update()
        total_g += g_loss.item()

    n = len(loader)
    return total_g / n, total_d / n


def run_gan_training(
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    generator: nn.Module,
    discriminator: nn.Module,
    adv_weight: float = 0.1,
    pretrain_epochs: int = 20,
    epochs: int = config.EPOCHS,
    lr: float = config.LR,
    ckpt_dir: Path,
    log_path: Path,
    device: torch.device | None = None,
    resume_from: Path | None = None,
    ckpt_every: int = 25,
    patience: int = 10,
    min_delta: float = 0.001,
    on_checkpoint: Callable[[Path], None] | None = None,
) -> list[tuple[float, float]]:
    """
    Train a projection-domain cGAN.

    Phase 1 — pretrain (epochs 1..pretrain_epochs):
        Generator trained with MSE only; discriminator is frozen.
    Phase 2 — adversarial (epochs pretrain_epochs+1..epochs):
        Joint G + D training with MSE + λ·LSGAN adversarial loss.

    Checkpoints contain both generator and discriminator state dicts, plus
    a 'model_state_dict' alias so run_eval.py can load them without changes.

    Args:
        generator:        G network (e.g. UNet1d)
        discriminator:    D network (e.g. PatchDiscriminator1d)
        adv_weight:       λ for adversarial term in G loss (default 0.1)
        pretrain_epochs:  epochs of MSE-only warm-start before introducing D
        epochs:           total epochs (pretrain + adversarial)
        lr:               Adam learning rate for both G and D
        patience:         early-stopping patience on val_nmse
        min_delta:        minimum improvement to reset patience counter

    Returns:
        history: list of (train_g_loss, val_loss) per epoch
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    generator     = generator.to(device)
    discriminator = discriminator.to(device)

    # GAN-standard Adam betas (0.5, 0.999) for more stable adversarial training
    opt_g = torch.optim.Adam(generator.parameters(),     lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

    scaler_g = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    scaler_d = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    n_g_params = sum(p.numel() for p in generator.parameters())
    n_d_params = sum(p.numel() for p in discriminator.parameters())
    print(f"Device        : {device}")
    print(f"Epochs        : {epochs}  (pretrain={pretrain_epochs}  adv={epochs - pretrain_epochs})")
    print(f"G params      : {n_g_params/1e6:.1f}M  |  D params : {n_d_params/1e6:.1f}M")
    print(f"Adv weight    : {adv_weight}  |  lr : {lr}")
    print(f"Ckpt every    : {ckpt_every}  |  Ckpts : {ckpt_dir}")

    start_epoch = 1
    if resume_from is not None:
        ckpt = torch.load(resume_from, map_location=device, weights_only=False)
        generator.load_state_dict(ckpt["generator_state_dict"])
        discriminator.load_state_dict(ckpt["discriminator_state_dict"])
        opt_g.load_state_dict(ckpt["optimizer_g_state_dict"])
        opt_d.load_state_dict(ckpt["optimizer_d_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        print(f"Resumed from {resume_from}  (epoch {ckpt['epoch']})")

    history: list[tuple[float, float]] = []
    best_nmse  = float("inf")
    no_improve = 0
    final_epoch = start_epoch + epochs - 1

    for epoch in range(start_epoch, start_epoch + epochs):
        adversarial = epoch > pretrain_epochs
        phase_tag   = "adv " if adversarial else "pre "

        train_g_loss, train_d_loss = train_one_epoch_gan(
            generator, discriminator, train_loader,
            opt_g, opt_d, device, scaler_g, scaler_d,
            adv_weight, adversarial,
        )
        val_loss, val_nmse = eval_one_epoch(generator, val_loader, device, _default_loss)

        history.append((train_g_loss, val_loss))

        # 2-epoch sanity check on fresh runs
        if len(history) == 2 and start_epoch == 1:
            if not (math.isfinite(train_g_loss) and math.isfinite(val_loss)):
                raise RuntimeError(
                    f"Non-finite GAN loss at epoch {epoch}: "
                    f"G={train_g_loss}  val={val_loss}"
                )
            if train_g_loss >= history[0][0]:
                raise RuntimeError(
                    f"Generator loss did not decrease after 2 pretrain epochs "
                    f"({history[0][0]:.4e} → {train_g_loss:.4e}). "
                    f"Check learning rate and data."
                )
            print("  [2-epoch check passed]", flush=True)

        append_log(log_path, epoch, train_g_loss, val_loss)

        if epoch % ckpt_every == 0 or epoch == final_epoch:
            ckpt_path = save_checkpoint_gan(
                ckpt_dir, generator, discriminator,
                opt_g, opt_d, epoch, train_g_loss, val_loss,
            )
            ckpt_str = ckpt_path.name
            if on_checkpoint is not None:
                on_checkpoint(ckpt_path)
        else:
            ckpt_str = "-"

        d_str = f"  D={train_d_loss:.4e}" if adversarial else ""
        print(
            f"epoch {epoch:4d} [{phase_tag}]  "
            f"G={train_g_loss:.4e}{d_str}  "
            f"val={val_loss:.4e}  val_nmse={val_nmse:.4f}  ckpt={ckpt_str}",
            flush=True,
        )

        # Early stopping on generator val_nmse
        if val_nmse < best_nmse - min_delta:
            best_nmse  = val_nmse
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(
                    f"  [early stop at epoch {epoch} — "
                    f"val_nmse has not improved by >{min_delta} for {patience} epochs]",
                    flush=True,
                )
                break

    return history


# ── Smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import csv as _csv

    SMOKE_EPOCHS     = 2
    SMOKE_BATCHES    = 2    # batches per epoch (same fixed data repeated)
    SMOKE_BATCH_SIZE = 2
    SMOKE_LR         = 1e-3  # higher than production to guarantee visible decrease
    SMOKE_OUT        = Path("smoke_output")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print(f"Smoke test  |  device={device}")
    print(f"  {SMOKE_EPOCHS} epochs × {SMOKE_BATCHES} batches × batch_size={SMOKE_BATCH_SIZE}")
    print("=" * 60)

    # Fixed-tensor dataset: every __getitem__ returns the same sample so the
    # model is guaranteed to overfit and show decreasing loss within 4 steps.
    torch.manual_seed(0)
    _fixed_inp = torch.randn(config.PROJ_LEN, config.N_INPUT_SPOKES)
    _fixed_tgt = torch.randn(config.PROJ_LEN, config.N_TARGET_SPOKES)

    class _FixedDataset(torch.utils.data.Dataset):
        def __init__(self, n: int):
            self.n = n

        def __len__(self) -> int:
            return self.n

        def __getitem__(self, _):
            return {
                "input":     _fixed_inp,
                "target":    _fixed_tgt,
                "spoke_idx": torch.arange(config.N_SPOKES),
            }

    n_samples = SMOKE_BATCHES * SMOKE_BATCH_SIZE
    train_loader = DataLoader(
        _FixedDataset(n_samples), batch_size=SMOKE_BATCH_SIZE, shuffle=False
    )
    val_loader = DataLoader(
        _FixedDataset(n_samples), batch_size=SMOKE_BATCH_SIZE, shuffle=False
    )

    history = run_training(
        train_loader,
        val_loader,
        epochs=SMOKE_EPOCHS,
        lr=SMOKE_LR,
        ckpt_dir=SMOKE_OUT / "checkpoints",
        log_path=SMOKE_OUT / "train_log.csv",
        device=device,
        ckpt_every=1,   # save every epoch so the smoke test can verify checkpoints
    )

    print()

    # ── Check 1: loss decreased ───────────────────────────────────────────────
    first_train, _ = history[0]
    last_train,  _ = history[-1]
    print(f"Train loss  epoch 1 → epoch 2:  {first_train:.6f} → {last_train:.6f}")
    assert last_train < first_train, (
        f"FAIL: train loss did not decrease ({first_train:.6f} → {last_train:.6f})"
    )
    print("  loss decreased  [OK]")

    # ── Check 2: one checkpoint per epoch ─────────────────────────────────────
    ckpts = sorted((SMOKE_OUT / "checkpoints").glob("epoch_*.pt"))
    assert len(ckpts) == SMOKE_EPOCHS, (
        f"FAIL: expected {SMOKE_EPOCHS} checkpoints, found {len(ckpts)}"
    )
    print(f"  checkpoints: {[c.name for c in ckpts]}  [OK]")

    # Verify checkpoint is loadable and contains expected keys
    ckpt = torch.load(ckpts[0], map_location="cpu", weights_only=False)
    for key in ("epoch", "model_state_dict", "optimizer_state_dict", "train_loss", "val_loss"):
        assert key in ckpt, f"FAIL: missing key '{key}' in checkpoint"
    print("  checkpoint keys valid  [OK]")

    # ── Check 3: log file has correct rows ────────────────────────────────────
    log_path = SMOKE_OUT / "train_log.csv"
    assert log_path.exists(), "FAIL: log file not created"
    with open(log_path) as f:
        rows = list(_csv.reader(f))
    # 1 header row + SMOKE_EPOCHS data rows
    assert len(rows) == SMOKE_EPOCHS + 1, (
        f"FAIL: expected {SMOKE_EPOCHS + 1} rows in log, found {len(rows)}"
    )
    print(f"  log rows (incl. header): {len(rows)}  [OK]")
    print(f"  log sample: {rows[1]}")

    print()
    print("All smoke checks passed.")
