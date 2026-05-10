"""
Shared train/val split utilities used by modal_app.py (training) and run_eval.py (evaluation).
Centralising here prevents the split algorithm from drifting between the two entry points.
"""

import json
import re
import warnings
from datetime import datetime, timezone
from pathlib import Path


def _patient_id(path: Path) -> int:
    """Extract numeric patient ID from fastMRI_breast_042_1.h5 → 42."""
    m = re.search(r"fastMRI_breast_(\d+)_\d+\.h5", path.name)
    return int(m.group(1)) if m else -1


def split_by_patient(
    data_dir: Path,
    train_frac: float = 0.8,
    max_train_files: int | None = None,
    max_val_files: int | None = None,
) -> tuple[list[Path], list[Path], list[Path]]:
    """
    Deterministic 80/20 patient-level split.  Both segments (_1 and _2) of the
    same patient always land in the same partition (no data leakage).

    Returns (train, val, test) where test = train-pool files beyond the
    max_train_files cap.  These files are never seen during training or
    early-stopping and serve as the held-out test set.

    max_train_files / max_val_files: optional hard cap applied after the split.
    """
    all_files   = sorted(data_dir.glob("fastMRI_breast_*.h5"))
    patient_ids = sorted({_patient_id(f) for f in all_files if _patient_id(f) >= 0})

    n_train   = max(1, int(train_frac * len(patient_ids)))
    train_ids = set(patient_ids[:n_train])

    train_pool = [f for f in all_files if _patient_id(f) in train_ids]
    val_files  = [f for f in all_files if _patient_id(f) not in train_ids]

    if max_train_files is not None:
        train_files = train_pool[:max_train_files]
        test_files  = train_pool[max_train_files:]
    else:
        train_files = train_pool
        test_files  = []

    if max_val_files is not None:
        val_files = val_files[:max_val_files]

    return train_files, val_files, test_files


def write_manifest(
    manifest_path: Path,
    experiment_name: str,
    undersampling: str,
    train_files: list[Path],
    val_files: list[Path],
    test_files: list[Path],
    max_train_files: int | None = None,
    max_val_files: int | None = None,
) -> None:
    """
    Write split_manifest.json with filenames only (portable across data_dir paths).
    """
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment":      experiment_name,
        "undersampling":   undersampling,
        "created_at":      datetime.now(timezone.utc).isoformat(),
        "max_train_files": max_train_files,
        "max_val_files":   max_val_files,
        "train_files":     [f.name for f in train_files],
        "val_files":       [f.name for f in val_files],
        "test_files":      [f.name for f in test_files],
    }
    manifest_path.write_text(json.dumps(payload, indent=2))


def load_manifest(manifest_path: Path) -> dict:
    return json.loads(manifest_path.read_text())


def resolve_val_files(
    manifest_path: Path | None,
    data_dir: Path,
    max_val_files: int | None = None,
) -> list[Path]:
    """
    Return the held-out validation files.

    Priority:
    1. Load filenames from manifest and resolve against data_dir.
    2. If manifest is absent or missing, warn and fall back to split_by_patient.
    """
    if manifest_path is not None and manifest_path.exists():
        manifest = load_manifest(manifest_path)
        val_files = [data_dir / name for name in manifest["val_files"]]
        missing = [f for f in val_files if not f.exists()]
        if missing:
            warnings.warn(
                f"{len(missing)} file(s) from manifest not found in {data_dir}: "
                + ", ".join(m.name for m in missing)
            )
        val_files = [f for f in val_files if f.exists()]
        print(f"Split manifest: loaded val patients "
              f"{sorted({_patient_id(f) for f in val_files})} from {manifest_path}")
    else:
        if manifest_path is not None:
            warnings.warn(
                f"Split manifest not found at {manifest_path}. "
                "Falling back to recomputed split — results may not match training "
                "if the data directory has changed."
            )
        else:
            warnings.warn(
                "No --manifest provided. Falling back to recomputed split — results "
                "may not match training if the data directory has changed."
            )
        _, val_files, _ = split_by_patient(data_dir)
        print(f"Recomputed split: val patients "
              f"{sorted({_patient_id(f) for f in val_files})}")

    if max_val_files is not None:
        val_files = val_files[:max_val_files]

    return val_files


def resolve_test_files(
    manifest_path: Path | None,
    data_dir: Path,
) -> list[Path]:
    """
    Return the held-out test files (train-pool patients excluded by the cap).

    Priority:
    1. Load filenames from manifest's test_files list.
    2. If manifest is absent/missing or has no test_files key, raise — test
       files cannot be safely recomputed without knowing the original cap.
    """
    if manifest_path is not None and manifest_path.exists():
        manifest = load_manifest(manifest_path)
        if not manifest.get("test_files"):
            raise ValueError(
                f"Manifest at {manifest_path} has no test_files entry. "
                "Re-run training with --max-train-files to generate a manifest "
                "that records the test split."
            )
        test_files = [data_dir / name for name in manifest["test_files"]]
        missing = [f for f in test_files if not f.exists()]
        if missing:
            warnings.warn(
                f"{len(missing)} test file(s) from manifest not found in {data_dir}: "
                + ", ".join(m.name for m in missing)
            )
        test_files = [f for f in test_files if f.exists()]
        print(f"Split manifest: loaded test patients "
              f"{sorted({_patient_id(f) for f in test_files})} from {manifest_path}")
        return test_files
    else:
        raise FileNotFoundError(
            f"--test-split requires a manifest (--manifest PATH). "
            f"{'Manifest not found at ' + str(manifest_path) + '.' if manifest_path else 'No --manifest provided.'} "
            "Download split_manifest.json from the checkpoint directory."
        )
