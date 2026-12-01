# fastMRI Breast — Radial MRI Reconstruction

Comparative study of discriminative vs. generative deep learning models for accelerated radial breast MRI reconstruction, operating in the projection (Radon) domain. Given 72 acquired golden-angle radial spokes (4× undersampling), each model predicts the remaining 216 spokes to complete a full 288-spoke acquisition.

![Reconstructions and absolute-error maps on a held-out test slice](assets/comparison.png)
*Held-out test patient 006, partition 40, 4× undersampling. Top: reconstructions with per-slice PSNR/SSIM. Bottom: absolute error vs. the fully sampled reference.*

## Results

4× undersampling, epoch-75 checkpoints, evaluated on 9 evenly spaced partitions of a held-out test patient (mean ± standard error).

| Method | NMSE ↓ | PSNR (dB) ↑ | SSIM ↑ |
|--------|--------|-------------|--------|
| Zero-filled (72 spokes) | 0.534 ± 0.006 | 18.9 ± 0.5 | 0.505 ± 0.009 |
| **U-Net** (discriminative) | **0.070 ± 0.009** | **30.1 ± 0.5** | **0.879 ± 0.012** |
| cGAN (U-Net generator + adversarial loss) | 0.074 ± 0.009 | 29.7 ± 0.5 | 0.875 ± 0.012 |
| CVAE (generative) | 0.107 ± 0.006 | 26.5 ± 0.4 | 0.867 ± 0.010 |
| PKT transformer | 0.284 ± 0.005 | 21.6 ± 0.5 | 0.741 ± 0.006 |

**Findings**

- Every learned model clearly beats the zero-filled baseline. The U-Net improves PSNR by ~11 dB and cuts NMSE by ~87%.
- At 4×, the discriminative U-Net is the strongest model. Adding an adversarial loss (cGAN) costs almost nothing in fidelity, and the CVAE trails by ~3.6 dB. That matches the study's hypothesis: when the problem is only moderately ill-posed, a well-tuned discriminative baseline is hard to beat.
- The PKT transformer (~52M params) underperforms the much smaller convolutional models. With only 5 training patients, the likely explanation is that a large transformer is data-starved here. That is a hypothesis; this study did not test it.
- **The CVAE's value is uncertainty, not peak PSNR.** Sampling its latent space gives a per-pixel σ map that tracks where the reconstruction is actually wrong, which could flag regions for radiologist review.

![CVAE mean reconstruction, per-pixel uncertainty, and absolute error](assets/cvae_uncertainty.png)

<img src="assets/calibration.png" alt="CVAE calibration: mean absolute error rises with predicted uncertainty" width="420" align="right">

**Uncertainty calibration.** Across 60 slices from all 6 held-out test scans, the CVAE's predicted σ correlates with absolute error: mean per-slice Spearman ρ = 0.48 ± 0.12 and Pearson r = 0.70. When pixels are binned by predicted uncertainty, mean error rises steadily with predicted σ, from ~0.10 in the lowest bins to ~0.68 in the highest (right).

**Evaluation protocol.** Splits are at the patient level, and both scans of a patient always land in the same split: train on patients 001–005, validate on 009–010, test on 006–008. The split is recorded in each checkpoint's `split_manifest.json`. Images are normalized by the 90th percentile of the reference before computing metrics, following Gao et al. (2022). This is a small-scale study, so read the numbers as a controlled comparison between architectures, not as state-of-the-art benchmarks.

<br clear="right">

## What's in this repo

- Four models with a shared I/O interface: a projection-domain transformer (PKT, ~52M params), a 1D U-Net, a conditional VAE and a conditional GAN
- Per-pixel uncertainty maps and calibration analysis from the CVAE
- Full NUFFT reconstruction pipeline (SigPy) with NMSE / PSNR / SSIM evaluation against a zero-filled baseline
- Cloud GPU training on [Modal](https://modal.com) with mixed precision, early stopping, resumable checkpoints and noise augmentation
- Patient-level train/val/test splits with a saved manifest per experiment

## Quick Start

```bash
pip install -r requirements.txt

# 1. Download fastMRI_breast_006_1.h5 from https://fastmri.med.nyu.edu/ (free, registration required)
#    and place it in data/
# 2. Download the PKT checkpoint from the v1.0 release:
#    https://github.com/parsa2010/fastmri-breast-reconstruction/releases/tag/v1.0
#    and save it as checkpoints/pkt_small_mse_kl/epoch_0075.pt
# 3. Evaluate all four models
python run_eval.py \
    --checkpoints unet:checkpoints/unet_mse/epoch_0075.pt cvae:checkpoints/cvae_mse_kl/epoch_0075.pt \
                  pkt_small:checkpoints/pkt_small_mse_kl/epoch_0075.pt cgan:checkpoints/cgan_proj/epoch_0075.pt \
    --data-dir data --n-files 1 --n-partitions 9
```

---

## Included Files

### Python source

| File | Required for eval? | Purpose |
|------|--------------------|---------|
| `config.py` | Yes | All geometry constants, model hyperparameters, and training settings |
| `model.py` | Yes | All model architectures: `PKTModelSmall`, `CVAEModel`, `UNet1d`, `PatchDiscriminator1d` |
| `evaluate.py` | Yes | NUFFT reconstruction pipeline, metric computation (NMSE/PSNR/SSIM), uncertainty sampling |
| `data_utils.py` | Yes | Train/val/test split logic and manifest utilities |
| `run_eval.py` | Yes | CLI — load checkpoints and compute metrics vs. zero-filled baseline |
| `plot_uncertainty.py` | Yes | CLI — generate CVAE uncertainty maps, calibration curves, sample grids |
| `plot_comparison.py` | Yes | CLI — publication-quality side-by-side reconstruction figures |
| `dataset.py` | No | Training-only HDF5 loader with memmap cache and noise augmentation |
| `train.py` | No | Training loop (AMP, early stopping, checkpointing) |
| `modal_app.py` | No | Modal cloud GPU orchestration for training |

### Data (download separately)

```
data/
    fastMRI_breast_006_1.h5   # patient 006, segment 1 (pre-contrast) — ~4.2 GB
```

The fastMRI data-sharing agreement does not allow redistribution, so the file is not in this repository. Download it from the [fastMRI portal](https://fastmri.med.nyu.edu/) and place it in `data/`. It contains 83 axial partitions across 16 coils. All evaluation commands below draw 9 evenly-spaced partitions from it, giving 9 samples per model — sufficient to reproduce the reported metrics and uncertainty figures.

### Checkpoints (4× undersampling, epoch 75)

```
checkpoints/
    unet_mse/epoch_0075.pt          # Discriminative U-Net baseline (~2.7M params, ~31 MB)
    cvae_mse_kl/epoch_0075.pt       # Conditional VAE — generative, produces uncertainty maps (~1M params, ~11 MB)
    pkt_small_mse_kl/epoch_0075.pt  # Projection-domain Transformer (~52M params, ~608 MB) — from the v1.0 release
    cgan_proj/epoch_0075.pt         # Conditional GAN with U-Net generator (~2.7M params, ~34 MB)
```

The U-Net, CVAE and cGAN checkpoints are in the repository. The PKT checkpoint is too large for git: download `pkt_small_mse_kl_epoch_0075.pt` from the [v1.0 release](https://github.com/parsa2010/fastmri-breast-reconstruction/releases/tag/v1.0) and save it as `checkpoints/pkt_small_mse_kl/epoch_0075.pt`.

---

## Full Dataset Reference

### Source and Access

The data come from the **fastMRI Breast** dataset, a publicly available radial k-space dataset of breast dynamic contrast-enhanced MRI released by NYU Langone Health.

> Solomon, E., Johnson, P. M., Tan, Z., Tibrewala, R., Lui, Y. W., Knoll, F., Moy, L., Kim, S. G., & Heacock, L. (2025). FastMRI Breast: A Publicly Available Radial k-Space Dataset of Breast Dynamic Contrast-Enhanced MRI. *Radiology: Artificial Intelligence*, 7(1). https://doi.org/10.1148/ryai.240345

- **Download portal**: https://fastmri.med.nyu.edu/
- **arXiv preprint**: https://arxiv.org/abs/2406.05270
- **Access requirement**: Free after accepting the NYU fastMRI Data Sharing Agreement (registration required). Intended for internal research and education only.

The full public dataset contains 275 cases (70 malignant, 158 benign, 47 no-lesion) with case-level clinical labels. Raw radial k-space and DICOM reconstructed images are provided.

---

### Complete File List

Files follow the naming convention `fastMRI_breast_{ID:03d}_{seg}.h5`, where `{ID}` is a three-digit zero-padded patient number and `{seg}` is `1` (pre-contrast) or `2` (post-contrast). Both segments of the same patient must always be in the same train/val split (enforced by `data_utils.py`) to prevent data leakage.

<details>
<summary>Full list of the 40 files in batches 1–2</summary>

**Batch 1 — IDs 001–010** (20 files)

| File | Patient | Segment | Notes |
|------|---------|---------|-------|
| `fastMRI_breast_001_1.h5` | 001 | 1 — pre-contrast | |
| `fastMRI_breast_001_2.h5` | 001 | 2 — post-contrast | |
| `fastMRI_breast_002_1.h5` | 002 | 1 — pre-contrast | |
| `fastMRI_breast_002_2.h5` | 002 | 2 — post-contrast | |
| `fastMRI_breast_003_1.h5` | 003 | 1 — pre-contrast | |
| `fastMRI_breast_003_2.h5` | 003 | 2 — post-contrast | |
| `fastMRI_breast_004_1.h5` | 004 | 1 — pre-contrast | |
| `fastMRI_breast_004_2.h5` | 004 | 2 — post-contrast | |
| `fastMRI_breast_005_1.h5` | 005 | 1 — pre-contrast | |
| `fastMRI_breast_005_2.h5` | 005 | 2 — post-contrast | |
| `fastMRI_breast_006_1.h5` | 006 | 1 — pre-contrast | held-out test scan used for the reported metrics |
| `fastMRI_breast_006_2.h5` | 006 | 2 — post-contrast | |
| `fastMRI_breast_007_1.h5` | 007 | 1 — pre-contrast | |
| `fastMRI_breast_007_2.h5` | 007 | 2 — post-contrast | |
| `fastMRI_breast_008_1.h5` | 008 | 1 — pre-contrast | |
| `fastMRI_breast_008_2.h5` | 008 | 2 — post-contrast | |
| `fastMRI_breast_009_1.h5` | 009 | 1 — pre-contrast | |
| `fastMRI_breast_009_2.h5` | 009 | 2 — post-contrast | |
| `fastMRI_breast_010_1.h5` | 010 | 1 — pre-contrast | |
| `fastMRI_breast_010_2.h5` | 010 | 2 — post-contrast | |

**Batch 2 — IDs 011–020** (20 files)

| File | Patient | Segment |
|------|---------|---------|
| `fastMRI_breast_011_1.h5` | 011 | 1 — pre-contrast |
| `fastMRI_breast_011_2.h5` | 011 | 2 — post-contrast |
| `fastMRI_breast_012_1.h5` | 012 | 1 — pre-contrast |
| `fastMRI_breast_012_2.h5` | 012 | 2 — post-contrast |
| `fastMRI_breast_013_1.h5` | 013 | 1 — pre-contrast |
| `fastMRI_breast_013_2.h5` | 013 | 2 — post-contrast |
| `fastMRI_breast_014_1.h5` | 014 | 1 — pre-contrast |
| `fastMRI_breast_014_2.h5` | 014 | 2 — post-contrast |
| `fastMRI_breast_015_1.h5` | 015 | 1 — pre-contrast |
| `fastMRI_breast_015_2.h5` | 015 | 2 — post-contrast |
| `fastMRI_breast_016_1.h5` | 016 | 1 — pre-contrast |
| `fastMRI_breast_016_2.h5` | 016 | 2 — post-contrast |
| `fastMRI_breast_017_1.h5` | 017 | 1 — pre-contrast |
| `fastMRI_breast_017_2.h5` | 017 | 2 — post-contrast |
| `fastMRI_breast_018_1.h5` | 018 | 1 — pre-contrast |
| `fastMRI_breast_018_2.h5` | 018 | 2 — post-contrast |
| `fastMRI_breast_019_1.h5` | 019 | 1 — pre-contrast |
| `fastMRI_breast_019_2.h5` | 019 | 2 — post-contrast |
| `fastMRI_breast_020_1.h5` | 020 | 1 — pre-contrast |
| `fastMRI_breast_020_2.h5` | 020 | 2 — post-contrast |

</details>

### HDF5 Contents

Each file contains two datasets:

| Dataset | Shape | Dtype | Description |
|---------|-------|-------|-------------|
| `kspace` | `(2, 288, 640, 16, 83)` | float64 | Dim 0: real/imaginary channels. Dim 1: 288 golden-angle radial spokes. Dim 2: 640 readout samples (2× oversampled; matrix = 320). Dim 3: 16 receiver coil elements. Dim 4: 83 acquired kz partitions. |
| `temptv` | `(192, 4, 320, 320)` | float64 | Temporally-regularized reference reconstruction. Dim 0: 192 reconstructed axial slices (from 83 acquired kz via partial Fourier 6/8). Dim 1: 4 time frames. Dim 2–3: 320×320 in-plane image. Not used by this project. |

This project uses only `kspace`. The `temptv` field contains the vendor-provided reference reconstruction and is included for completeness.

---

## Key Parameters (`config.py`)

| Constant | Value | Description |
|----------|-------|-------------|
| `N_SPOKES` | 288 | Total golden-angle radial spokes in full acquisition |
| `N_INPUT_SPOKES` | 72 | Acquired spokes (model input) — 4× undersampling |
| `N_TARGET_SPOKES` | 216 | Spokes to predict (model output) |
| `N_READOUT` | 640 | Readout samples per spoke (2× oversampled) |
| `MATRIX` | 320 | Reconstructed in-plane image size (pixels) |
| `N_COILS` | 16 | Receiver coils |
| `N_PARTITIONS` | 83 | Axial kz partitions per file |
| `PROJ_LEN` | 1280 | Projection vector length = `2 × N_READOUT` (real ∥ imag concatenated) |
| `VAE_LATENT_DIM` | 256 | CVAE global latent dimension |
| `VAE_BETA` | 0.0001 | KL divergence weight (annealed 0 → 0.0001 over first 20 epochs) |
| `EVAL_NOISE_SNR_DB` | 30.0 | Fixed noise SNR at evaluation time (dB) |
| `NOISE_SNR_RANGE_DB` | (20.0, 40.0) | Training noise augmentation range (dB) |
| `EPOCHS` | 75 | Training epochs (checkpoints provided at epoch 75) |
| `BATCH_SIZE` | 1024 | Training batch size |
| `LR` | 1e-4 | Adam learning rate |

---

## System Requirements

- **Python**: 3.10 or later
- **GPU**: CUDA-capable GPU strongly recommended. NUFFT reconstruction is CPU-compatible but slow (~5–10 minutes per partition on CPU vs. seconds on GPU). The PKT model (~52M params) is especially slow on CPU.
- **RAM**: 8 GB minimum; 16 GB recommended
- **Disk**: ~5 GB for the included files; ~40 GB if the full dataset is downloaded

---

## Dependencies

No compilation step is required — this is a pure Python project.

```bash
pip install -r requirements.txt
```

For a CUDA build of PyTorch, install it first from the [PyTorch index](https://pytorch.org/get-started/locally/) (e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu118`), then run the line above.

> **SigPy note**: `sigpy` provides the Non-Uniform FFT (NUFFT) used for image reconstruction. If the pip install fails, try `pip install sigpy --no-build-isolation` or install from source at [github.com/mikgroup/sigpy](https://github.com/mikgroup/sigpy).

Tested with: `torch==2.2`, `numpy==1.26`, `sigpy==0.1.26`, `scikit-image==0.22`, `scipy==1.12`, `h5py==3.10`, `matplotlib==3.8`.

---

## Reproducing Results

All commands assume you are running from the project root (the directory containing this README). The single HDF5 file you downloaded lives at `data/fastMRI_breast_006_1.h5`. Its 83 partitions are sufficient to reproduce all metrics and uncertainty figures.

### 1. Reconstruction Metrics (NMSE / PSNR / SSIM)

Evaluates all four 4× models against the zero-filled baseline, prints a comparison table, and saves a bar chart.

```bash
python run_eval.py \
    --checkpoints \
        unet:checkpoints/unet_mse/epoch_0075.pt \
        cvae:checkpoints/cvae_mse_kl/epoch_0075.pt \
        pkt_small:checkpoints/pkt_small_mse_kl/epoch_0075.pt \
        cgan:checkpoints/cgan_proj/epoch_0075.pt \
    --data-dir data \
    --undersampling 4x \
    --n-files 1 \
    --n-partitions 9 \
    --output-json results/metrics_4x.json \
    --output-plot figures/metrics_4x.png
```

**Key flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--checkpoints` | (required) | One or more `NAME:PATH` pairs. Names: `unet`, `cvae`, `pkt_small`, `cgan` |
| `--data-dir` | `fastMRI_breast_IDS_001_010` | Directory containing the HDF5 files |
| `--undersampling` | `4x` | Spoke split preset: `4x` (72 acquired / 216 predicted) or `8x` (36/252) |
| `--n-files` | 2 | Number of HDF5 files to use (set to `1` for the single downloaded file) |
| `--n-partitions` | 9 | Partition indices sampled per file (evenly spaced across 0–82) |
| `--output-json` | None | Save per-method summary to this JSON path |
| `--output-plot` | `figures/metrics_comparison.png` | Path for the bar-chart figure |

The script prints a table of mean ± standard error for each method (zero-filled baseline, U-Net, CVAE, PKT, cGAN) and saves the same summary to `--output-json`.

Metrics follow the Gao et al. (2022) convention: both images are normalized by the 90th percentile of the reference before computing NMSE, PSNR, and SSIM.

---

### 2. CVAE Uncertainty Maps (single slice)

Generates uncertainty maps, stochastic sample grids, calibration curves, and overlay figures for one axial partition. The CVAE draws a different latent sample per forward pass, producing a meaningful per-pixel standard deviation map. Partition 40 is the approximate axial center.

```bash
python plot_uncertainty.py \
    --checkpoint checkpoints/cvae_mse_kl/epoch_0075.pt \
    --model cvae \
    --h5-file data/fastMRI_breast_006_1.h5 \
    --partition 40 \
    --n-samples 50 \
    --undersampling 4x \
    --output-dir figures/uncertainty_cvae
```

**Key flags:**

| Flag | Default | Description |
|------|---------|-------------|
| `--checkpoint` | (required) | Path to the `.pt` checkpoint file |
| `--model` | (required) | Model type: `cvae`, `unet`, or `pkt_small`. Use `unet` for cGAN checkpoints |
| `--h5-file` | — | HDF5 file to use (single-slice mode) |
| `--partition` | 40 | kz partition index (0–82) |
| `--n-samples` | 50 | Monte Carlo draws from the CVAE posterior |
| `--n-show` | 8 | Samples shown in the sample-grid figure |
| `--undersampling` | `4x` | Must match the checkpoint's training split |
| `--output-dir` | `figures` | Root directory for all output files |

**Outputs written to `--output-dir`:**

| File | Description |
|------|-------------|
| `<tag>_overview.png` | 4-panel: Reference \| Zero-filled \| CVAE Mean \| Uncertainty (σ) |
| `<tag>_overlay.png` | 4-panel: Reference \| Mean recon \| Uncertainty \| Absolute error |
| `<tag>_samples.png` | Grid of `--n-show` stochastic reconstructions vs. reference |
| `<tag>_profile.png` | Uncertainty map + row-averaged σ profile |
| `<tag>_cal_curve.png` | Calibration curve: mean error per uncertainty quantile bin |
| `uncertainty_maps/<slice>_U.npy` | Per-pixel std map (float32, 320×320) |
| `uncertainty_maps/<slice>_E.npy` | Per-pixel absolute error map (float32, 320×320) |
| `<tag>_arrays.npz` | All images and maps in one compressed NumPy archive |

---

### 3. Uncertainty Maps — All Models

The deterministic models (U-Net, PKT, cGAN) can also be run through `plot_uncertainty.py`. Their std maps will be ~0, confirming they are deterministic. Use `--model unet` for the cGAN checkpoint since it shares the U-Net generator architecture.

```bash
# U-Net (deterministic — std ≈ 0)
python plot_uncertainty.py \
    --checkpoint checkpoints/unet_mse/epoch_0075.pt \
    --model unet \
    --h5-file data/fastMRI_breast_006_1.h5 \
    --partition 40 --n-samples 10 --undersampling 4x \
    --output-dir figures/uncertainty_unet

# cGAN (deterministic — use --model unet, same U-Net generator architecture)
python plot_uncertainty.py \
    --checkpoint checkpoints/cgan_proj/epoch_0075.pt \
    --model unet \
    --h5-file data/fastMRI_breast_006_1.h5 \
    --partition 40 --n-samples 10 --undersampling 4x \
    --output-dir figures/uncertainty_cgan

# PKT (deterministic — std ≈ 0)
python plot_uncertainty.py \
    --checkpoint checkpoints/pkt_small_mse_kl/epoch_0075.pt \
    --model pkt_small \
    --h5-file data/fastMRI_breast_006_1.h5 \
    --partition 40 --n-samples 10 --undersampling 4x \
    --output-dir figures/uncertainty_pkt
```

---

### 4. Side-by-Side Comparison Figure

Produces a publication-quality 2-row figure (magnitude reconstructions on top, absolute error maps on bottom) across all four models for a single slice.

```bash
python plot_comparison.py \
    --checkpoints \
        unet:checkpoints/unet_mse/epoch_0075.pt \
        cvae:checkpoints/cvae_mse_kl/epoch_0075.pt \
        pkt_small:checkpoints/pkt_small_mse_kl/epoch_0075.pt \
        cgan:checkpoints/cgan_proj/epoch_0075.pt \
    --h5-file data/fastMRI_breast_006_1.h5 \
    --partition 40 \
    --undersampling 4x \
    --output figures/comparison_p40.png
```

---

## Reconstruction Pipeline Overview

```
HDF5 kspace (2, 288, 640, 16, 83) float64
    └─ select partition p → (288, 640, 16) complex64

    ┌── Acquired spokes [0:72] ───────────────────────────────────────┐
    │   1D IFFT along readout → concat real+imag → proj (1280, 72)    │
    │   Add eval noise (30 dB SNR) → normalize by input RMS           │
    │                                                                   │
    │   Model(inp) → predicted projections (1280, 216)                │
    │   FFT back → k-space of missing spokes                          │
    └── Combine: 72 acquired + 216 predicted k-space ─────────────────┤
                                                                        │
    Adjoint NUFFT per coil → Sum-of-Squares → image (320×320)         │
                                                                        ▼
    Metrics vs. reference (all 288 GT spokes → NUFFT → SOS)
    Both images normalized by 90th percentile of reference
    before computing NMSE / PSNR / SSIM
```

---

## Model Architectures

All models share the same I/O signature:

```python
pred, mus, log_vars = model(inp, tgt=None)
# inp:           (B, 1280, 72)   — input projections
# tgt:           (B, 1280, 216)  — target projections (None at inference)
# pred:          (B, 1280, 216)  — predicted projections
# mus, log_vars: list of VAE latent stats ([] for non-VAE models)
```

| Model | Class | Params | Architecture |
|-------|-------|--------|--------------|
| U-Net | `UNet1d` | ~2.7M | 3-level 1D UNet, skip connections, MaxPool1d / ConvTranspose1d |
| CVAE | `CVAEModel` | ~1M | Global latent z∈ℝ²⁵⁶, per-frequency linear encoder/decoder |
| PKT | `PKTModelSmall` | ~52M | 3× independent Transformers (d_model=512, 3 layers, 8 heads) |
| cGAN | `UNet1d` + `PatchDiscriminator1d` | ~2.7M + 239K | U-Net generator; discriminator used only during training |

---

## Citations

**fastMRI Breast dataset:**
> Solomon, E., Johnson, P. M., Tan, Z., Tibrewala, R., Lui, Y. W., Knoll, F., Moy, L., Kim, S. G., & Heacock, L. (2025). FastMRI Breast: A Publicly Available Radial k-Space Dataset of Breast Dynamic Contrast-Enhanced MRI. *Radiology: Artificial Intelligence*, 7(1). https://doi.org/10.1148/ryai.240345

**PKT — projection-domain preprocessing pipeline and transformer architecture:**
> Gao, C., Shih, S.-F., Finn, J. P., & Zhong, X. (2022). A Projection-Based K-Space Transformer Network for Undersampled Radial MRI Reconstruction with Limited Training Subjects. In *Medical Image Computing and Computer-Assisted Intervention (MICCAI 2022)*, LNCS 13436, pp. 726–736. https://doi.org/10.1007/978-3-031-16446-0_69

---

## License

Code is released under the [MIT License](LICENSE). The fastMRI Breast data are subject to the NYU fastMRI Data Sharing Agreement and are not covered by this license.
