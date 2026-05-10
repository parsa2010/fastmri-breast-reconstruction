# fastMRI Breast — Project Guide

## What this project does
Radial k-space projection completion: given 72 acquired golden-angle radial spokes, predict the remaining 216 spokes (4× undersampling, 288 total). Models operate in projection domain (1D IFFT of each spoke → concatenate real+imag → PROJ_LEN=1280). Training and inference run on Modal cloud GPUs.

## File map
| File | Purpose |
|------|---------|
| `config.py` | All constants (geometry, model hyperparams, training settings) |
| `dataset.py` | `BreastProjectionDataset` — HDF5 loader with memmap cache and noise augmentation |
| `model.py` | All architectures: `PKTModelSmall`, `CVAEModel`, `UNet1d`, `PatchDiscriminator1d` |
| `train.py` | `run_training`, `run_gan_training`, AMP, early stopping, checkpointing |
| `evaluate.py` | NUFFT recon, metrics (NMSE/PSNR/SSIM), iterative CS baseline, uncertainty sampling |
| `modal_app.py` | Modal orchestration — defines experiments, DataLoaders, launches training |
| `run_eval.py` | CLI to evaluate a checkpoint vs iterative CS and zero-filled baselines |
| `plot_uncertainty.py` | Paper-quality uncertainty figures from CVAE samples |

## Key constants (config.py)
```
N_INPUT_SPOKES  = 72     N_TARGET_SPOKES = 216    N_SPOKES = 288
PROJ_LEN        = 1280   MATRIX = 320             N_COILS  = 16
N_PARTITIONS    = 83     BATCH_SIZE = 256         LR = 1e-4
NOISE_SNR_RANGE_DB = (20.0, 40.0)   EVAL_NOISE_SNR_DB = 30.0
```

## Models
All forward signatures: `(inp, tgt=None) -> (pred, mus, log_vars)`
- `inp`: `(B, 1280, 72)` — input projections
- `tgt`: `(B, 1280, 216)` — target projections (None at inference)
- `pred`: `(B, 1280, 216)`
- `mus`, `log_vars`: lists of VAE latent stats (empty `[]` for non-VAE models)

| Model | Params | Notes |
|-------|--------|-------|
| `PKTModelSmall` | ~52M | 3× PKTTransformer, d_model=512, n_layers=3, n_heads=8 |
| `CVAEModel` | ~1M | Global latent z=(B,256), per-frequency Linear encoder/decoder |
| `UNet1d` | ~2.7M | 3-level 1D UNet, skip connections, MaxPool1d/ConvTranspose1d |
| `PatchDiscriminator1d` | ~239K | Used only in GAN training with UNet1d as generator |

## Experiments (modal_app.py)
```python
EXPERIMENTS = {
    "pkt_small_mse_kl": (PKTModelSmall, _loss_mse_kl,   ...),
    "cvae_mse_kl":      (CVAEModel,     _loss_cvae_kl,  ...),
    "unet_mse":         (UNet1d,        _loss_mse_only, ...),
}
GAN_EXPERIMENTS = {
    "cgan_proj": { gen=UNet1d, disc=PatchDiscriminator1d, adv_weight=0.1, pretrain_epochs=20 }
}
```

## Training commands
```bash
# Single experiment (detached — survives terminal close)
modal run --detach modal_app.py --experiment cvae_mse_kl

# Resume after preemption
modal run --detach modal_app.py --experiment cvae_mse_kl \
    --resume-from checkpoints/cvae_mse_kl/epoch_0013.pt

# All experiments in parallel
modal run --detach modal_app.py
```

## Evaluation
```bash
python run_eval.py --checkpoint epoch_0050.pt --model unet \
    --data-dir fastMRI_breast_IDS_001_010

# Flags: --model [unet|cvae|pkt_small]  --n-partitions 9  --n-files 2
#        --iter-lamda 0.005  --iter-max-iter 50
```
Output: Model | Iterative CS | Zero-filled table with NMSE/PSNR/SSIM.

## Data pipeline
1. HDF5 kspace: `(2, 288, 640, 16, 83)` float64 → complex64 `(288, 640, 16, 83)`
2. 1D IFFT along readout → concat real+imag → `(1280, 288, 16, 83)` float32
3. Saved as memmap `.npy` in `/data/projection_cache/` (built once, shared across workers)
4. Per-sample: add Gaussian noise (20–40 dB SNR), normalize by input RMS

**Patient-level 80/20 train/val split** — both segments (`_1`, `_2`) of same patient always in same split.

## Modal infrastructure
- Volume: `fastmri-breast` mounted at `/data`
- GPU: `T4:1` (on-demand, no preemption)
- Memory: 16,384 MB
- DataLoader: `num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=4`
- Checkpoints: every 5 epochs → `/data/checkpoints/<experiment>/epoch_XXXX.pt`
- Loss log: `/data/train_log_<experiment>.csv`
- `vol.commit()` called after each checkpoint so files are downloadable immediately

## Training details
- **AMP**: `torch.cuda.amp.autocast(bfloat16)` + `GradScaler`; loss computed in float32
- **Early stopping**: patience=10, min_delta=0.001 on `val_nmse`
- **NMSE metric**: `sum((pred-tgt)²) / sum(tgt²)` — scale-invariant, main training signal
- **Sanity check**: first 2 epochs run before full training begins on fresh starts
- **GAN phases**: epochs 1–20 pretrain generator (MSE only), epochs 21–100 adversarial (LSGAN)

## Evaluation pipeline (evaluate.py)
- Trajectory: golden-angle radial, coords in `[-160, 160]` for 320×320 image
- Reference: all 288 GT spokes → adjoint NUFFT → SOS
- Model: 72 acquired + 216 predicted spokes → NUFFT → SOS
- Zero-filled: 72 spokes only → NUFFT → SOS (no density compensation)
- Iterative CS: L1-wavelet per coil via SigPy, lambda auto-scaled to `lamda × 99th_pct(|y|)`
- Metrics normalized by 90th percentile of reference image before NMSE/PSNR/SSIM

## Known issues / decisions
- **No DCF on ZF/model baselines**: density compensation worsens results at 4× undersampling (amplifies aliasing from missing spokes)
- **CVAE posterior collapse risk**: monitor val_nmse; if stuck near 1.0, reduce VAE_BETA
- **UNet result**: NMSE≈0.023, PSNR≈33.3, SSIM≈0.929 at epoch 50 — strong baseline
- **GPU utilization ~30%**: CVAE/UNet are small; bottleneck is data loading, not GPU
- **Checkpoint naming**: all experiments save `epoch_XXXX.pt`; use `--experiment` flag to keep them in separate subdirectories

---

## Research Direction & Project Goals

This project is a comparative study of generative vs. discriminative deep learning models for accelerated radial breast MRI reconstruction, operating in projection (Radon) domain following the preprocessing pipeline established by Gao et al. (2022) (PKT paper, available in project files).

**Central research question:** Do generative models in projection space offer advantages over discriminative baselines for accelerated radial breast MRI, and under what conditions?

**Core narrative:** The discriminative UNet baseline is strong and generative models are expected to underperform at 4x undersampling — this is the intended result, not a failure. The paper's contribution is characterizing when and why generative models fail or close the gap. The key hypothesis is that generative models become competitive at 8x undersampling where the problem is more ill-posed.

**The CVAE's uncertainty maps are a standalone clinical contribution** independent of SSIM performance — high-uncertainty regions serve as flags for radiologist review and should be reported and evaluated regardless of reconstruction quality.

### What Not To Do
- Do not suggest k-space vs. projection domain as a comparison angle — they are related by an invertible linear transform and unlikely to show meaningful empirical differences
- Do not treat generative models underperforming the UNet as a problem to fix — it is the expected and scientifically interesting result
- Image-domain and projection-domain model pairs must have identical architectures so that domain is the only variable being changed

### Undersampling Experiments
All models are trained at both 4x (216/72 spoke split) and 8x (36/252 spoke split) undersampling. The `--undersampling` flag controls this. Log the spoke split in run metadata so results are unambiguous.

### Perceptual Loss Implementation
Perceptual loss uses frozen VGG16 up to relu3_3, L1 on feature maps, computed on NUFFT-reconstructed images with λ_p=0.01. If NUFFT is not fully differentiable through autograd, detach the reconstructed image before the VGG forward pass — the MSE term already handles the projection-domain gradient path.
