# Acquisition constants (from paper Table 1 / HDF5 inspection)
N_SPOKES     = 288
N_READOUT    = 640      # 2× oversampled readout; reconstructed matrix = 320
N_COILS      = 16
N_PARTITIONS = 83       # acquired kz partitions, each treated as an independent 2D slice
MATRIX       = 320      # in-plane reconstructed image size (pixels)

# Available undersampling presets — (n_acquired, n_predicted), sum = N_SPOKES
UNDERSAMPLING = {
    "4x": (72, 216),   # 72 acquired + 216 predicted  (current default)
    "8x": (36, 252),   # 36 acquired + 252 predicted
}

# Active spoke split.  These are mutated at startup by modal_app.py when
# --undersampling is passed.  All model __init__ methods and loss functions
# read from here at call time, so mutating before instantiation is sufficient.
N_INPUT_SPOKES  = 72
N_TARGET_SPOKES = 216
PROJ_LEN        = 2 * N_READOUT  # 1280  (real || imag concatenated per spoke)

# Data paths
DATA_ROOT  = "/data"        # Modal Volume mount point
SAMPLE_DIR = "data/sample"  # local single-file smoke-test

# PKTModelSmall transformer hyperparameters — read by PKTModelSmall.__init__
D_MODEL_SMALL  = 512
N_HEADS_SMALL  = 8
N_LAYERS_SMALL = 3
D_FF_SMALL     = 1024
DROPOUT        = 0.1

# VAE bottleneck
# Global latent: mu/log_var shape is (B, VAE_LATENT_DIM); KL scaled by VAE_BETA directly.
VAE_LATENT_DIM = 256    # global latent dimension (mu / log_var size)
VAE_BETA       = 0.0001 # KL weight; annealed 0 → VAE_BETA over first 20 epochs

# Training
BATCH_SIZE = 1024
LR         = 1e-4
EPOCHS     = 75

# Acquisition noise simulation (complex Gaussian added to projection data).
# Models trained with noise are forced to handle ill-posed reconstruction,
# which favours generative models over deterministic regressors like UNet.
#
# NOISE_SNR_RANGE_DB: (min, max) SNR in dB drawn uniformly each sample during
#   training — acts as data augmentation across the noise regime.
#   20 dB → noise_std = 10 % of signal RMS  (challenging)
#   40 dB → noise_std =  1 % of signal RMS  (mild)
#   Set to None to disable noise entirely.
#
# EVAL_NOISE_SNR_DB: fixed SNR used at evaluation time for reproducibility.
NOISE_SNR_RANGE_DB: tuple | None = (20.0, 40.0)
EVAL_NOISE_SNR_DB:  float        = 30.0
