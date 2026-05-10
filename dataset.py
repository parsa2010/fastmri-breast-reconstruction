"""
BreastProjectionDataset

Each item is one (coil, partition) pair from a fastMRI Breast HDF5 file.
The 83 kz partitions are treated as independent 2D slices — no kz IFFT.

Data flow per item:
  kspace (2, 288, 640, 16, 83) float64
  → complex64 (288, 640, 16, 83)
  → select (coil c, partition p) → (288, 640)
  → IFFT along readout (axis 1) → (288, 640) complex projections
  → concat [real, imag] along axis 1 → (288, 1280) float32
  → transpose → (1280, 288)
  → split: input  [:, :N_INPUT_SPOKES]   (1280, 72)
           target [:, N_INPUT_SPOKES:]   (1280, 216)
"""

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

import config


class BreastProjectionDataset(Dataset):
    """
    Args:
        h5_paths:  list of Path or str pointing to fastMRI Breast HDF5 files
        cache_dir: optional directory on the Modal Volume to persist projection
                   caches as .npy files.  When set, caches are saved on first
                   access and mmap'd on subsequent runs/workers — this allows
                   num_workers > 0 without each worker rebuilding the cache.
    """

    def __init__(self, h5_paths: list, cache_dir: Path | None = None,
                 use_kspace: bool = False):
        self._paths      = [Path(p) for p in h5_paths]
        self._cache_dir  = Path(cache_dir) if cache_dir is not None else None
        self._use_kspace = use_kspace
        self._cache: dict[str, np.ndarray] = {}

        # Build flat index: list of (path, coil_idx, partition_idx)
        self._index: list[tuple[Path, int, int]] = []
        for path in self._paths:
            for c in range(config.N_COILS):
                for p in range(config.N_PARTITIONS):
                    self._index.append((path, c, p))

        # Pre-build all caches in the main process before DataLoader workers
        # are spawned.  Workers then mmap existing files — no rebuild needed.
        if self._cache_dir is not None:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            for path in self._paths:
                self._get_projection(path)

    def __len__(self) -> int:
        return len(self._index)

    def _get_projection(self, path: Path) -> np.ndarray:
        """Return projection (or raw k-space) array for one file, using disk cache."""
        key = str(path)
        if key not in self._cache:
            if self._cache_dir is not None:
                stem = path.stem + ("_kspace" if self._use_kspace else "")
                npy  = self._cache_dir / (stem + ".npy")
                if npy.exists():
                    print(f"  mmap {path.name}", flush=True)
                    self._cache[key] = np.load(npy, mmap_mode="r")
                else:
                    arr = self._build_projection_cache(path)
                    np.save(npy, arr)
                    self._cache[key] = np.load(npy, mmap_mode="r")
            else:
                self._cache[key] = self._build_projection_cache(path)
        return self._cache[key]

    def __getitem__(self, idx: int) -> dict:
        path, coil, partition = self._index[idx]

        # .copy() ensures writeable array even when proj is backed by a memmap
        proj = self._get_projection(path)[:, :, coil, partition]
        inp  = proj[:, :config.N_INPUT_SPOKES].copy()
        tgt = proj[:, config.N_INPUT_SPOKES:].copy()

        # Acquisition noise simulation — drawn fresh each access so every epoch
        # sees different noise (implicit data augmentation).
        if config.NOISE_SNR_RANGE_DB is not None:
            snr_db     = np.random.uniform(*config.NOISE_SNR_RANGE_DB)
            signal_rms = float(np.sqrt(np.mean(inp ** 2))) + 1e-8
            noise_std  = signal_rms / (10 ** (snr_db / 20.0))
            inp += (noise_std * np.random.randn(*inp.shape)).astype(np.float32)
            tgt += (noise_std * np.random.randn(*tgt.shape)).astype(np.float32)

        # Per-sample normalisation: divide both halves by the RMS of the
        # (possibly noisy) input so all samples arrive at unit input energy.
        scale = float(np.sqrt(np.mean(inp ** 2))) + 1e-8
        inp /= scale
        tgt /= scale

        return {
            "input":     torch.from_numpy(inp),
            "target":    torch.from_numpy(tgt),
            "spoke_idx": torch.arange(config.N_SPOKES, dtype=torch.long),
        }

    # ── internal ─────────────────────────────────────────────────────────────

    def _build_projection_cache(self, path: Path) -> np.ndarray:
        """Load one HDF5 file and return projection (or raw k-space) tensor.

        Returns:
            ndarray of shape (PROJ_LEN, N_SPOKES, N_COILS, N_PARTITIONS) float32
        """
        domain = "k-space" if self._use_kspace else "projection"
        print(f"Building {domain} cache for {path.name} ...", flush=True)

        with h5py.File(path, "r") as f:
            raw = f["kspace"][:]  # (2, 288, 640, 16, 83) float64

        kspace = (raw[0] + 1j * raw[1]).astype(np.complex64)
        # (N_SPOKES, N_READOUT, N_COILS, N_PARTITIONS)

        if self._use_kspace:
            data_complex = kspace          # raw k-space — skip IFFT
        else:
            data_complex = np.fft.ifft(kspace, axis=1)   # projection domain

        proj = np.concatenate(
            [data_complex.real, data_complex.imag], axis=1
        ).astype(np.float32)  # (N_SPOKES, PROJ_LEN, N_COILS, N_PARTITIONS)

        return proj.transpose(1, 0, 2, 3)  # (PROJ_LEN, N_SPOKES, N_COILS, N_PARTITIONS)


# ── smoke test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sample_dir = Path(config.SAMPLE_DIR)
    h5_files = sorted(sample_dir.glob("*.h5"))
    assert len(h5_files) == 1, f"Expected 1 file in {sample_dir}, found {len(h5_files)}"

    dataset = BreastProjectionDataset(h5_files)

    expected_len = config.N_COILS * config.N_PARTITIONS
    print(f"Dataset length: {len(dataset)}  (expected {expected_len})")
    assert len(dataset) == expected_len

    item = dataset[0]
    print(f"item[0] input    : {item['input'].shape}    (expected [1280, 72])")
    print(f"item[0] target   : {item['target'].shape}   (expected [1280, 216])")
    print(f"item[0] spoke_idx: {item['spoke_idx'].shape} (expected [288])")

    assert item["input"].shape  == (config.PROJ_LEN, config.N_INPUT_SPOKES)
    assert item["target"].shape == (config.PROJ_LEN, config.N_TARGET_SPOKES)
    assert item["spoke_idx"].shape == (config.N_SPOKES,)

    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    batch = next(iter(loader))
    print(f"batch  input    : {batch['input'].shape}  (expected [4, 1280, 72])")
    print(f"batch  target   : {batch['target'].shape} (expected [4, 1280, 216])")

    assert not torch.isnan(batch["input"]).any(),  "NaN in input"
    assert not torch.isnan(batch["target"]).any(), "NaN in target"
    assert not torch.isinf(batch["input"]).any(),  "Inf in input"
    assert not torch.isinf(batch["target"]).any(), "Inf in target"

    print("No NaN/Inf detected. All shapes OK.")
