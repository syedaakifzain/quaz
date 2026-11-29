"""
NPZ Dataset Loader and Patient-Grouped Split Manager for v3.0.0.

Loads the pre-extracted NPZ feature files and provides:
- Validated EEGDataset loading with strict metadata, schema, and split validation
- Patient-grouped Leave-One-Out (LOSO) fold generation
- Leakage prevention (all preprocessing fitted on train partition only)
- Train/val/test split tracking
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np

from src.v3_0_0.npz_builder import FEATURE_COLUMNS, PATIENT_SPLITS, TOTAL_FEATURES

logger = logging.getLogger(__name__)

REQUIRED_NPZ_KEYS = {
    "X", "y", "start_seconds", "feature_columns", "filename", "subject", "split"
}
VALID_SPLITS = {"train", "val", "test"}


# ─────────────────────────────────────────────────
# Data Structures
# ─────────────────────────────────────────────────

@dataclass
class EEGDataset:
    """Complete validated EEG dataset with patient grouping."""
    X: np.ndarray                   # (n_windows, n_features) float32
    y: np.ndarray                   # (n_windows,) int8
    patient_groups: np.ndarray      # (n_windows,) str — patient ID per window
    subjects: np.ndarray            # (n_windows,) str — same as patient_groups for CHB-MIT
    recording_ids: np.ndarray       # (n_windows,) str — recording stem (e.g. "chb01_03")
    splits: np.ndarray              # (n_windows,) str — "train"/"val"/"test"
    start_seconds: np.ndarray       # (n_windows,) float32
    feature_columns: np.ndarray     # (n_features,) str
    
    @property
    def n_windows(self) -> int:
        return len(self.y)
    
    @property
    def n_features(self) -> int:
        return self.X.shape[1]
    
    @property
    def unique_patients(self) -> list[str]:
        return sorted(set(self.patient_groups.tolist()))
    
    @property
    def n_seizure(self) -> int:
        return int(np.sum(self.y == 1))
    
    @property
    def n_non_seizure(self) -> int:
        return int(np.sum(self.y == 0))
    
    def summary(self) -> str:
        return (
            f"EEGDataset: {self.n_windows} windows, {self.n_features} features, "
            f"{len(self.unique_patients)} patients | "
            f"Seizure: {self.n_seizure}, Non-seizure: {self.n_non_seizure}"
        )


@dataclass
class LOSOFold:
    """One Leave-One-Subject-Out fold with strict leakage prevention."""
    fold_index: int
    test_patient: str
    train_patients: list[str]
    # Raw (unprocessed) arrays — split by patient group
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    # Metadata for reproducibility
    train_recording_ids: np.ndarray
    test_recording_ids: np.ndarray
    
    @property
    def n_train(self) -> int:
        return len(self.y_train)
    
    @property
    def n_test(self) -> int:
        return len(self.y_test)
    
    def leakage_check(self) -> bool:
        """Verify no test recording appears in train set."""
        train_recs = set(self.train_recording_ids.tolist())
        test_recs = set(self.test_recording_ids.tolist())
        overlap = train_recs & test_recs
        if overlap:
            logger.error("LEAKAGE DETECTED: %s appear in both splits!", overlap)
            return False
        return True


# ─────────────────────────────────────────────────
# Loader
# ─────────────────────────────────────────────────

def load_dataset(
    features_dir: str | Path,
    metadata_path: str | Path | None = None,
    expected_features: int = TOTAL_FEATURES,
    strict: bool = True,
    patient_splits: dict[str, str] | None = None,
) -> EEGDataset:
    """
    Load all NPZ files from features_dir and return a validated EEGDataset.
    
    Args:
        features_dir: Directory containing *.npz files.
        metadata_path: Optional path to dataset_metadata.json for validation.
        expected_features: Expected number of features per window.
        strict: If True, raise on validation failures. If False, warn and continue.
        patient_splits: Mapping of patient_id -> split ('train', 'val', 'test').
            Defaults to authoritative PATIENT_SPLITS.
    
    Returns:
        EEGDataset with concatenated data from all recordings.
    """
    features_dir = Path(features_dir)
    if not features_dir.is_dir():
        raise FileNotFoundError(f"Features directory not found: {features_dir}")
    
    # Exclude any temporary checkpoint files
    files = sorted([
        p for p in features_dir.glob("*.npz")
        if not p.name.endswith(".tmp.npz") and not p.name.endswith("_tmp.npz")
    ])
    if not files:
        raise FileNotFoundError(f"No valid NPZ files found in {features_dir}")
    
    logger.info("Loading %d NPZ files from %s", len(files), features_dir)
    
    if patient_splits is None:
        patient_splits = PATIENT_SPLITS

    # Load metadata if available
    meta_recordings: dict[str, dict] = {}
    if metadata_path is not None:
        mpath = Path(metadata_path)
        if mpath.exists():
            with mpath.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            for rec in meta.get("recordings", []):
                rid = rec.get("recording")
                if rid:
                    meta_recordings[rid] = rec
    
    X_parts, y_parts, t_parts = [], [], []
    group_parts, subject_parts, rec_parts, split_parts = [], [], [], []
    reference_columns = None
    loaded_recording_ids: set[str] = set()
    
    for path in files:
        recording_id = path.stem
        
        # 1. Reject duplicate recording IDs
        if recording_id in loaded_recording_ids:
            msg = f"Duplicate recording ID encountered: '{recording_id}' in {path.name}"
            if strict:
                raise ValueError(msg)
            logger.warning(msg)
            continue

        try:
            with np.load(path, allow_pickle=False) as data:
                missing = REQUIRED_NPZ_KEYS - set(data.files)
                if missing:
                    msg = f"{path.name} missing keys: {sorted(missing)}"
                    if strict:
                        raise ValueError(msg)
                    logger.warning(msg)
                    continue
                
                X = data["X"].astype(np.float32)
                y = data["y"].astype(np.int8)
                times = data["start_seconds"].astype(np.float32)
                columns = data["feature_columns"]
                stored_filename = str(data["filename"].item())
                subject = str(data["subject"].item())
                split = str(data["split"].item())
        except Exception as e:
            msg = f"Failed to load {path.name}: {e}"
            if strict:
                raise
            logger.warning(msg)
            continue
        
        # 2. Validate stored filename against NPZ stem
        expected_stem = Path(stored_filename).stem
        if expected_stem != recording_id:
            msg = (
                f"{path.name}: stored filename '{stored_filename}' "
                f"stem does not match NPZ filename '{recording_id}'"
            )
            if strict:
                raise ValueError(msg)
            logger.warning(msg)

        # 3. Validate subject from recording ID
        expected_subject = recording_id.split("_")[0]
        if subject != expected_subject:
            msg = (
                f"{path.name}: stored subject '{subject}' does not match "
                f"recording prefix '{expected_subject}'"
            )
            if strict:
                raise ValueError(msg)
            logger.warning(msg)

        # 4. Validate split value and alignment with patient_splits mapping
        if split not in VALID_SPLITS:
            msg = f"{path.name}: invalid split '{split}'. Must be one of {VALID_SPLITS}"
            if strict:
                raise ValueError(msg)
            logger.warning(msg)

        if subject in patient_splits:
            expected_split = patient_splits[subject]
            if split != expected_split:
                msg = (
                    f"{path.name}: split '{split}' does not match configured "
                    f"split '{expected_split}' for patient '{subject}'"
                )
                if strict:
                    raise ValueError(msg)
                logger.warning(msg)

        # 5. Shape and dimensions validation
        if X.ndim != 2:
            raise ValueError(f"{path.name}: X must be 2D, got shape {X.shape}")
        if X.shape[1] != expected_features:
            raise ValueError(
                f"{path.name}: expected {expected_features} features, got {X.shape[1]}"
            )
        if len(X) != len(y) or len(X) != len(times):
            raise ValueError(f"{path.name}: X/y/times length mismatch")
        
        # 6. Feature column dimensions and contents consistency
        if len(columns) != expected_features:
            raise ValueError(
                f"{path.name}: feature_columns count {len(columns)} != {expected_features}"
            )
        if reference_columns is None:
            reference_columns = columns.copy()
            if not np.array_equal(reference_columns, FEATURE_COLUMNS):
                raise ValueError(
                    f"{path.name}: feature schema does not match canonical FEATURE_COLUMNS"
                )
        elif not np.array_equal(reference_columns, columns):
            raise ValueError(f"{path.name}: feature schema mismatch with previous files")
        
        # 7. Finite timestamps check
        if not np.isfinite(times).all():
            raise ValueError(f"{path.name}: timestamps contain non-finite values")

        # 8. Finite features check
        if not np.isfinite(X).all():
            n_bad = int((~np.isfinite(X)).sum())
            msg = f"{path.name}: X contains {n_bad} non-finite (NaN/Inf) values"
            if strict:
                raise ValueError(msg)
            logger.warning("%s → replacing with 0 in non-strict mode", msg)
            X = np.where(np.isfinite(X), X, 0.0)
        
        # 9. Labels binary check
        if not np.isin(y, [0, 1]).all():
            raise ValueError(f"{path.name}: labels must be 0 or 1")
        
        n_windows = len(X)
        X_parts.append(X)
        y_parts.append(y)
        t_parts.append(times)
        group_parts.append(np.full(n_windows, subject, dtype="<U10"))
        subject_parts.append(np.full(n_windows, subject, dtype="<U10"))
        rec_parts.append(np.full(n_windows, recording_id, dtype="<U20"))
        split_parts.append(np.full(n_windows, split, dtype="<U10"))
        loaded_recording_ids.add(recording_id)
    
    if not X_parts:
        raise RuntimeError("No valid recordings were loaded.")
    
    dataset = EEGDataset(
        X=np.concatenate(X_parts, axis=0),
        y=np.concatenate(y_parts),
        patient_groups=np.concatenate(group_parts),
        subjects=np.concatenate(subject_parts),
        recording_ids=np.concatenate(rec_parts),
        splits=np.concatenate(split_parts),
        start_seconds=np.concatenate(t_parts),
        feature_columns=reference_columns,
    )
    
    logger.info(dataset.summary())
    return dataset


# ─────────────────────────────────────────────────
# Patient-Grouped LOSO Split Manager
# ─────────────────────────────────────────────────

def create_loso_folds(dataset: EEGDataset) -> list[LOSOFold]:
    """
    Create Leave-One-Subject-Out folds.
    
    Each fold holds one patient out as test; trains on all others.
    Leakage prevention is guaranteed by patient-group masking.
    
    Args:
        dataset: Loaded EEGDataset.
    
    Returns:
        List of LOSOFold objects, one per patient.
    """
    patients = dataset.unique_patients
    patient_arr = dataset.patient_groups
    folds: list[LOSOFold] = []
    
    for fold_idx, test_patient in enumerate(patients):
        test_mask = patient_arr == test_patient
        train_mask = ~test_mask
        
        train_patients = sorted(set(patient_arr[train_mask].tolist()))
        
        fold = LOSOFold(
            fold_index=fold_idx,
            test_patient=test_patient,
            train_patients=train_patients,
            X_train=dataset.X[train_mask],
            y_train=dataset.y[train_mask],
            X_test=dataset.X[test_mask],
            y_test=dataset.y[test_mask],
            train_recording_ids=dataset.recording_ids[train_mask],
            test_recording_ids=dataset.recording_ids[test_mask],
        )
        
        # Mandatory leakage check
        assert fold.leakage_check(), f"Fold {fold_idx} has data leakage!"
        
        logger.info(
            "Fold %d: test=%s (%d windows), train=%s (%d windows) "
            "[seizure train=%d, seizure test=%d]",
            fold_idx, test_patient, fold.n_test,
            train_patients, fold.n_train,
            int(np.sum(fold.y_train == 1)), int(np.sum(fold.y_test == 1)),
        )
        
        folds.append(fold)
    
    return folds


def undersample_majority(
    X: np.ndarray,
    y: np.ndarray,
    ratio: float = 1.0,
    random_seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Undersample majority class (non-seizure) to achieve target ratio.
    
    Args:
        X: Feature matrix.
        y: Labels.
        ratio: Target non_seizure / seizure ratio.
        random_seed: Random seed for reproducibility.
    
    Returns:
        (X_balanced, y_balanced)
    """
    rng = np.random.RandomState(random_seed)
    seizure_idx = np.where(y == 1)[0]
    non_seizure_idx = np.where(y == 0)[0]
    
    n_seizure = len(seizure_idx)
    if n_seizure == 0:
        logger.warning("No seizure samples — returning as-is")
        return X, y
    
    target_non_seizure = min(int(n_seizure * ratio), len(non_seizure_idx))
    sampled_non_seizure = rng.choice(non_seizure_idx, size=target_non_seizure, replace=False)
    
    keep = np.sort(np.concatenate([seizure_idx, sampled_non_seizure]))
    logger.info(
        "Balanced: %d seizure + %d non-seizure → %d total (ratio %.1f:1)",
        n_seizure, target_non_seizure, len(keep), target_non_seizure / max(n_seizure, 1),
    )
    return X[keep], y[keep]
