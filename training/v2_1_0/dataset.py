"""Validated NPZ dataset loader for Quantum EEG v2.1.0."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class EEGDataset:
    X: np.ndarray
    y: np.ndarray
    patient_groups: np.ndarray
    subjects: np.ndarray
    recording_ids: np.ndarray
    splits: np.ndarray
    start_seconds: np.ndarray
    feature_columns: np.ndarray


def load_dataset(
    features_dir: str | Path,
    metadata_path: str | Path,
    expected_recordings: int = 645,
    expected_features: int = 621,
    expected_windows: int = 7760,
) -> EEGDataset:
    """Load and validate pre-extracted EEG features and patient metadata."""

    features_dir = Path(features_dir)
    metadata_path = Path(metadata_path)

    if not features_dir.is_dir():
        raise FileNotFoundError(f"Feature directory not found: {features_dir}")

    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if metadata.get("total_features") != expected_features:
        raise ValueError("Metadata feature count does not match configuration.")

    recordings = metadata.get("recordings")
    if not isinstance(recordings, list):
        raise ValueError("Metadata must contain a recordings list.")

    recording_map = {}

    for record in recordings:
        recording_id = record.get("recording")

        if not recording_id or recording_id in recording_map:
            raise ValueError(f"Missing or duplicate recording ID: {recording_id}")

        required = ("subject", "patient_group", "split")
        if any(not record.get(key) for key in required):
            raise ValueError(f"Incomplete metadata for {recording_id}")

        recording_map[recording_id] = record

    files = sorted(features_dir.glob("*.npz"))

    if len(files) != expected_recordings:
        raise ValueError(
            f"Expected {expected_recordings} NPZ files, found {len(files)}."
        )

    if len(recording_map) != expected_recordings:
        raise ValueError(
            f"Expected {expected_recordings} metadata recordings, "
            f"found {len(recording_map)}."
        )

    X_parts, y_parts, time_parts = [], [], []
    group_parts, subject_parts = [], []
    recording_parts, split_parts = [], []

    reference_columns = None
    loaded_ids = set()

    for path in files:
        recording_id = path.stem

        if recording_id not in recording_map:
            raise ValueError(f"No metadata mapping for {recording_id}")

        if recording_id in loaded_ids:
            raise ValueError(f"Duplicate NPZ recording: {recording_id}")

        record = recording_map[recording_id]

        with np.load(path, allow_pickle=False) as data:
            required_keys = {
                "X", "y", "start_seconds",
                "feature_columns", "filename", "subject", "split"
            }

            missing = required_keys.difference(data.files)
            if missing:
                raise ValueError(f"{path.name} is missing keys: {sorted(missing)}")

            X = data["X"]
            y = data["y"]
            times = data["start_seconds"]
            columns = data["feature_columns"]

            subject = str(data["subject"].item())
            split = str(data["split"].item())

        if X.ndim != 2 or X.shape[1] != expected_features:
            raise ValueError(f"Invalid feature shape in {path.name}: {X.shape}")

        if y.ndim != 1 or times.ndim != 1:
            raise ValueError(f"Invalid label/time dimensions in {path.name}")

        if not (len(X) == len(y) == len(times)):
            raise ValueError(f"Window count mismatch in {path.name}")

        if not np.isfinite(X).all():
            raise ValueError(f"Non-finite feature values in {path.name}")

        if not np.isin(y, [0, 1]).all():
            raise ValueError(f"Invalid labels in {path.name}")

        if not np.isfinite(times).all():
            raise ValueError(f"Invalid timestamps in {path.name}")

        if reference_columns is None:
            reference_columns = columns.copy()
        elif not np.array_equal(reference_columns, columns):
            raise ValueError(f"Feature schema mismatch in {path.name}")

        if len(columns) != expected_features:
            raise ValueError(f"Invalid feature column count in {path.name}")

        if subject != record["subject"]:
            raise ValueError(f"Subject mismatch in {path.name}")

        if split != record["split"]:
            raise ValueError(f"Split mismatch in {path.name}")

        n_windows = len(X)

        X_parts.append(X)
        y_parts.append(y)
        time_parts.append(times)

        group_parts.append(
            np.full(n_windows, record["patient_group"], dtype=str)
        )
        subject_parts.append(np.full(n_windows, subject, dtype=str))
        recording_parts.append(np.full(n_windows, recording_id, dtype=str))
        split_parts.append(np.full(n_windows, split, dtype=str))

        loaded_ids.add(recording_id)

    missing_ids = set(recording_map) - loaded_ids
    if missing_ids:
        raise ValueError(f"Missing NPZ recordings: {sorted(missing_ids)[:10]}")

    X_all = np.concatenate(X_parts, axis=0)
    y_all = np.concatenate(y_parts)
    times_all = np.concatenate(time_parts)

    if len(X_all) != expected_windows:
        raise ValueError(
            f"Expected {expected_windows} windows, found {len(X_all)}."
        )

    return EEGDataset(
        X=X_all,
        y=y_all,
        patient_groups=np.concatenate(group_parts),
        subjects=np.concatenate(subject_parts),
        recording_ids=np.concatenate(recording_parts),
        splits=np.concatenate(split_parts),
        start_seconds=times_all,
        feature_columns=reference_columns,
    )
