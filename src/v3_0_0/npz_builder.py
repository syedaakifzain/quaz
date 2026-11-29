"""
NPZ Dataset Builder for Quantum EEG v3.0.0.

Production-ready pipeline:
Reads raw EDF files from the authoritative CHB-MIT extracted directory,
validates 23-channel 10-20 bipolar montage, segments into 2-second windows,
labels seizure/non-seizure based on verified summary annotations, extracts
621 deterministic features per window, and saves as NPZ files.

Includes:
- Strict patient-level train/validation/test split isolation (zero leakage)
- Verified summary interval parsing with explicit error reporting for missing annotations
- Atomic, unique-temp-file checkpoints with full array & metadata integrity validation
- Resumability across processes and machine restarts without overwriting valid files
- Full audit recording in dataset_metadata.json (including known CHB07 manifest discrepancy)
- Genuinely read-only dry-run mode (no directory creation, no writing metadata, no file mutation)
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import mne
import numpy as np
from scipy import signal as sp_signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from core.exceptions import AnnotationParseError

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────
# Constants & Paths
# ─────────────────────────────────────────────────

SFREQ = 256.0
SEGMENT_SECONDS = 2.0
SAMPLES_PER_SEGMENT = int(SFREQ * SEGMENT_SECONDS)  # 512 samples
FILTER_LOW = 0.5
FILTER_HIGH = 40.0

DEFAULT_DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "chbmit_official"
    / "extracted"
    / "chb-mit-scalp-eeg-database-1.0.0"
)
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "features_23ch_621_v3_0_0"

# 23 standard CHB-MIT channels in canonical order
CHANNELS_23 = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
    "P7-T7", "T7-FT9", "FT9-FT10", "FT10-T8", "T8-P8",
]

# Explicit patient-level splits covering all 24 CHB-MIT patients
PATIENT_SPLITS: dict[str, str] = {
    # Train: 17 patients
    "chb01": "train",
    "chb02": "train",
    "chb03": "train",
    "chb04": "train",
    "chb05": "train",
    "chb07": "train",
    "chb08": "train",
    "chb13": "train",
    "chb14": "train",
    "chb15": "train",
    "chb16": "train",
    "chb17": "train",
    "chb18": "train",
    "chb19": "train",
    "chb20": "train",
    "chb21": "train",
    "chb24": "train",
    # Validation: 3 patients
    "chb06": "val",
    "chb11": "val",
    "chb23": "val",
    # Test: 4 patients
    "chb09": "test",
    "chb10": "test",
    "chb12": "test",
    "chb22": "test",
}

# Authoritative set of exactly 24 required CHB-MIT patients
EXPECTED_PATIENTS = {f"chb{i:02d}" for i in range(1, 25)}

# ─────────────────────────────────────────────────
# Channel Selection
# ─────────────────────────────────────────────────

def select_23_channels(raw: mne.io.Raw) -> np.ndarray:
    """
    Select the 23 standard CHB-MIT channels by index.
    Returns data array of shape (23, n_samples).
    
    Handles MNE's automatic renaming of duplicate channels (such as T8-P8-0 / T8-P8-1).
    """
    raw_channels = list(raw.ch_names)
    available = []
    for ch in raw_channels:
        norm = ch.strip().upper()
        if norm.endswith("-0") or norm.endswith("-1"):
            base = norm[:-2]
            if base in ("T8-P8", "P7-T7"):
                norm = base
        available.append(norm)
    
    selected_indices = []
    name_counts: dict[str, int] = {}
    
    for target in CHANNELS_23:
        t_upper = target.upper()
        seen = name_counts.get(t_upper, 0)
        matches = [i for i, ch in enumerate(available) if ch == t_upper]
        if len(matches) == 0:
            raise ValueError(
                f"Channel '{target}' not found in EDF. "
                f"Available: {raw.ch_names}"
            )
        idx = matches[seen] if seen < len(matches) else matches[-1]
        selected_indices.append(idx)
        name_counts[t_upper] = seen + 1
    
    data, _ = raw[selected_indices, :]
    return data  # shape (23, n_samples)


# ─────────────────────────────────────────────────
# Feature Extraction (Deterministic 621 Features)
# ─────────────────────────────────────────────────

_EPS = 1e-12
_TRAPZ = getattr(np, "trapezoid", getattr(np, "trapz", None))

FEATURE_NAMES_PER_CH = [
    "wavelet_approx_energy", "wavelet_detail1_energy", "wavelet_detail2_energy",
    "wavelet_detail3_energy", "wavelet_detail4_energy", "wavelet_detail5_energy",
    "shannon_entropy", "log_energy_entropy", "sample_entropy", "permutation_entropy",
    "delta_power", "theta_power", "alpha_power", "beta_power", "gamma_power",
    "delta_relative_power", "theta_relative_power", "alpha_relative_power",
    "beta_relative_power", "gamma_relative_power",
    "hjorth_activity", "hjorth_mobility", "hjorth_complexity",
    "mean_absolute_value", "rms_amplitude", "zero_crossing_rate", "kurtosis",
]
N_FEATS_PER_CH = len(FEATURE_NAMES_PER_CH)  # 27
TOTAL_FEATURES = 23 * N_FEATS_PER_CH       # 621

FEATURE_COLUMNS = np.array(
    [f"{ch}__{feat}" for ch in CHANNELS_23 for feat in FEATURE_NAMES_PER_CH],
    dtype=str
)
assert len(FEATURE_COLUMNS) == TOTAL_FEATURES, f"{len(FEATURE_COLUMNS)} != {TOTAL_FEATURES}"


def _wavelet_energies(sig: np.ndarray) -> list[float]:
    import pywt
    coeffs = pywt.wavedec(sig, "db4", level=5)
    return [float(np.sum(c ** 2)) for c in coeffs]


def _shannon_entropy(sig: np.ndarray) -> float:
    hist, _ = np.histogram(sig, bins=64, density=True)
    hist = hist[hist > 0]
    p = hist / (hist.sum() + _EPS)
    return float(-np.sum(p * np.log2(p + _EPS)))


def _log_energy_entropy(sig: np.ndarray) -> float:
    sq = sig ** 2
    sq = sq[sq > _EPS]
    return float(np.sum(np.log(sq))) if len(sq) > 0 else 0.0


def _sample_entropy_fast(sig: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
    sub = sig[:min(128, len(sig))]
    n = len(sub)
    if n < 2 * m + 1:
        return 0.0
    r = r_factor * np.std(sub)
    if r < _EPS:
        return 0.0

    def _matches(dim: int) -> int:
        count = 0
        patterns = np.array([sub[i:i + dim] for i in range(n - dim + 1)])
        n_pat = len(patterns)
        for i in range(n_pat):
            diffs = np.max(np.abs(patterns[i + 1:] - patterns[i]), axis=1)
            count += int(np.sum(diffs < r))
        return count

    a = _matches(m + 1)
    b = _matches(m)
    if b == 0 or a == 0:
        return 0.0
    return float(-np.log(a / b))


def _permutation_entropy(sig: np.ndarray, m: int = 3, delay: int = 1) -> float:
    from itertools import permutations
    n = len(sig)
    n_patterns = n - (m - 1) * delay
    if n_patterns <= 0:
        return 0.0

    patterns = np.zeros((n_patterns, m))
    for i in range(m):
        patterns[:, i] = sig[i * delay:i * delay + n_patterns]

    ranks = np.argsort(patterns, axis=1)
    all_perms = list(permutations(range(m)))
    perm_to_idx = {p: i for i, p in enumerate(all_perms)}

    counts = np.zeros(len(all_perms), dtype=np.int32)
    for r in ranks:
        idx = perm_to_idx.get(tuple(r), 0)
        counts[idx] += 1

    counts = counts[counts > 0]
    p = counts / counts.sum()
    pe = -np.sum(p * np.log2(p))
    pe_norm = pe / np.log2(len(all_perms))
    return float(np.clip(pe_norm, 0.0, 1.0))


def _band_powers(sig: np.ndarray, sfreq: float) -> list[float]:
    freqs, psd = sp_signal.welch(sig, fs=sfreq, nperseg=min(len(sig), 256))
    bands = [
        (0.5, 4.0),
        (4.0, 8.0),
        (8.0, 13.0),
        (13.0, 30.0),
        (30.0, 45.0),
    ]
    abs_powers = []
    for low, high in bands:
        mask = (freqs >= low) & (freqs < high)
        if mask.any():
            bp = float(_TRAPZ(psd[mask], freqs[mask]))
        else:
            bp = 0.0
        abs_powers.append(max(bp, 0.0))

    total = sum(abs_powers) + _EPS
    rel_powers = [bp / total for bp in abs_powers]
    return abs_powers + rel_powers


def _hjorth(sig: np.ndarray) -> list[float]:
    activity = float(np.var(sig))
    d1 = np.diff(sig)
    d2 = np.diff(d1)
    var_d1 = np.var(d1) if len(d1) > 0 else 0.0
    var_d2 = np.var(d2) if len(d2) > 0 else 0.0

    mobility = float(np.sqrt(var_d1 / (activity + _EPS)))
    complexity = float(
        np.sqrt((var_d2 / (var_d1 + _EPS)) / (var_d1 / (activity + _EPS) + _EPS))
    )
    return [activity, mobility, complexity]


def _zero_crossing_rate(sig: np.ndarray) -> float:
    zero_crossings = np.where(np.diff(np.sign(sig) >= 0))[0]
    return float(len(zero_crossings) / max(len(sig) - 1, 1))


def extract_621_features(segment: np.ndarray, sfreq: float = SFREQ) -> np.ndarray:
    """
    Extract 621 features from (23, 512) segment.
    Returns float32 array of shape (621,).
    """
    from scipy.stats import kurtosis as sc_kurtosis
    assert segment.shape[0] == 23
    all_feats: list[float] = []
    for ch in range(23):
        sig = segment[ch]
        # wavelet energies: 6
        all_feats.extend(_wavelet_energies(sig))
        # entropies: 4
        all_feats.append(_shannon_entropy(sig))
        all_feats.append(_log_energy_entropy(sig))
        all_feats.append(_sample_entropy_fast(sig))
        all_feats.append(_permutation_entropy(sig))
        # band powers: 10
        all_feats.extend(_band_powers(sig, sfreq))
        # hjorth: 3
        all_feats.extend(_hjorth(sig))
        # time-domain: 4
        all_feats.append(float(np.mean(np.abs(sig))))
        all_feats.append(float(np.sqrt(np.mean(sig ** 2))))
        all_feats.append(_zero_crossing_rate(sig))
        all_feats.append(float(sc_kurtosis(sig)))

    vec = np.array(all_feats, dtype=np.float32)
    bad = ~np.isfinite(vec)
    if bad.any():
        vec[bad] = 0.0
    return vec


# ─────────────────────────────────────────────────
# Annotation Models & Parsing
# ─────────────────────────────────────────────────

@dataclass
class SeizureInterval:
    """A single seizure interval within a recording."""
    start_seconds: float
    end_seconds: float


@dataclass
class FileAnnotation:
    """Seizure annotations for one EDF file."""
    file_name: str
    num_seizures: int
    seizure_intervals: list[SeizureInterval] = field(default_factory=list)


@dataclass
class SubjectAnnotations:
    """All annotations for one CHB-MIT subject."""
    subject_id: str
    sampling_rate_hz: float | None
    channel_names: list[str]
    file_annotations: dict[str, FileAnnotation] = field(default_factory=dict)


def parse_summary_file(summary_path: Path) -> SubjectAnnotations:
    """Parse a CHB-MIT summary text file into SubjectAnnotations."""
    if not summary_path.exists():
        raise AnnotationParseError(f"Summary file not found: {summary_path}")

    subject_id = summary_path.stem.split("-")[0]

    try:
        text = summary_path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        raise AnnotationParseError(
            f"Failed to read summary file {summary_path}: {e}"
        ) from e

    sampling_rate: float | None = None
    rate_match = re.search(r"Data Sampling Rate:\s*(\d+)\s*Hz", text)
    if rate_match:
        sampling_rate = float(rate_match.group(1))

    channel_names: list[str] = []
    for ch_match in re.finditer(r"Channel\s+\d+:\s*(\S+)", text):
        ch_name = ch_match.group(1).strip()
        if ch_name not in channel_names:
            channel_names.append(ch_name)

    file_annotations: dict[str, FileAnnotation] = {}
    file_blocks = re.split(r"(?=File Name:)", text)

    for block in file_blocks:
        block = block.strip()
        if not block.startswith("File Name:"):
            continue

        fname_match = re.search(r"File Name:\s*(\S+)", block)
        if not fname_match:
            continue
        file_name = fname_match.group(1).strip()

        if file_name in file_annotations:
            raise AnnotationParseError(
                f"Duplicate file entry '{file_name}' found in {summary_path.name}."
            )

        n_seizures_match = re.search(
            r"Number of Seizures in File:\s*(\d+)", block
        )
        if not n_seizures_match:
            raise AnnotationParseError(
                f"Missing 'Number of Seizures in File' field for {file_name} in {summary_path.name}."
            )
        num_seizures = int(n_seizures_match.group(1))

        starts = re.findall(
            r"Seizure(?:\s+\d+)?\s+Start\s+Time:\s*(\d+)\s*seconds", block
        )
        ends = re.findall(
            r"Seizure(?:\s+\d+)?\s+End\s+Time:\s*(\d+)\s*seconds", block
        )

        if len(starts) != len(ends):
            raise AnnotationParseError(
                f"Mismatched seizure start/end counts in {summary_path.name} for {file_name} "
                f"(starts={len(starts)}, ends={len(ends)})"
            )

        intervals: list[SeizureInterval] = []
        for s_str, e_str in zip(starts, ends):
            s_val = float(s_str)
            e_val = float(e_str)
            if s_val >= e_val:
                raise AnnotationParseError(
                    f"Invalid interval in {summary_path.name} for {file_name}: "
                    f"start ({s_val}) >= end ({e_val})"
                )
            intervals.append(SeizureInterval(start_seconds=s_val, end_seconds=e_val))

        if len(intervals) != num_seizures:
            raise AnnotationParseError(
                f"Expected {num_seizures} seizures for {file_name} in {summary_path.name} "
                f"but parsed {len(intervals)} intervals."
            )

        file_annotations[file_name] = FileAnnotation(
            file_name=file_name,
            num_seizures=num_seizures,
            seizure_intervals=intervals,
        )

    logger.debug(
        "Parsed annotations for subject %s: %d files, %d with seizures",
        subject_id,
        len(file_annotations),
        sum(1 for fa in file_annotations.values() if fa.num_seizures > 0),
    )

    return SubjectAnnotations(
        subject_id=subject_id,
        sampling_rate_hz=sampling_rate,
        channel_names=channel_names,
        file_annotations=file_annotations,
    )


def discover_summary_file(subject_dir: Path) -> Path | None:
    """Find the summary file for a CHB-MIT subject directory."""
    candidates = list(subject_dir.glob("*-summary.txt"))
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        logger.warning(
            "Multiple summary files in %s: %s — using first.",
            subject_dir, [c.name for c in candidates],
        )
        return candidates[0]
    return None


# ─────────────────────────────────────────────────
# NPZ File Validation & Safe Checkpoints
# ─────────────────────────────────────────────────

def validate_existing_npz(
    npz_path: Path,
    expected_subject: str,
    expected_split: str,
    expected_features: int = TOTAL_FEATURES,
) -> tuple[bool, str, dict | None]:
    """
    Validate an existing NPZ file against required keys, shapes, finite values, and metadata.
    Returns (is_valid, reason, stats_dict).
    """
    if not npz_path.exists():
        return False, "File does not exist", None

    try:
        with np.load(npz_path, allow_pickle=False) as data:
            required_keys = {
                "X", "y", "start_seconds", "feature_columns",
                "filename", "subject", "split"
            }
            missing_keys = required_keys - set(data.files)
            if missing_keys:
                return False, f"Missing required keys: {sorted(missing_keys)}", None

            X = data["X"]
            y = data["y"]
            t = data["start_seconds"]
            cols = data["feature_columns"]
            stored_fname = str(data["filename"].item())
            subject_val = str(data["subject"].item())
            split_val = str(data["split"].item())

            if Path(stored_fname).stem != npz_path.stem:
                return False, f"Filename stem '{stored_fname}' != npz stem '{npz_path.stem}'", None
            if X.ndim != 2:
                return False, f"X is not 2D: shape={X.shape}", None
            if X.shape[1] != expected_features:
                return False, f"X feature dim {X.shape[1]} != {expected_features}", None
            if y.ndim != 1 or t.ndim != 1:
                return False, f"y or start_seconds not 1D (y:{y.shape}, t:{t.shape})", None
            if not (len(X) == len(y) == len(t)):
                return False, f"Length mismatch: X={len(X)}, y={len(y)}, t={len(t)}", None
            if len(cols) != expected_features:
                return False, f"feature_columns len {len(cols)} != {expected_features}", None
            if not np.array_equal(cols, FEATURE_COLUMNS):
                return False, "feature_columns schema mismatch", None
            if not np.isfinite(X).all():
                return False, "Non-finite values present in X", None
            if not np.isin(y, [0, 1]).all():
                return False, "Labels y contain values outside {0, 1}", None
            if not np.isfinite(t).all():
                return False, "Non-finite start_seconds timestamps", None

            if subject_val != expected_subject:
                return False, f"Subject mismatch: stored '{subject_val}' != expected '{expected_subject}'", None
            if split_val != expected_split:
                return False, f"Split mismatch: stored '{split_val}' != expected '{expected_split}'", None

            n_total = len(y)
            n_seiz = int(np.sum(y == 1))
            stats = {
                "recording": npz_path.stem,
                "subject": expected_subject,
                "split": expected_split,
                "patient_group": expected_subject,
                "n_windows": n_total,
                "n_seizure": n_seiz,
                "n_non_seizure": n_total - n_seiz,
                "skipped": True,
            }
            return True, "Valid", stats
    except Exception as exc:
        return False, f"Corrupt or unreadable NPZ: {exc}", None


# ─────────────────────────────────────────────────
# EDF Processor
# ─────────────────────────────────────────────────

def process_edf(
    edf_path: Path,
    subject_id: str,
    split: str,
    output_dir: Path,
    annotations: SubjectAnnotations,
    dry_run: bool = False,
    max_windows: int | None = None,
) -> dict:
    """
    Process one EDF file into an NPZ.
    Returns a dict with recording stats or error info.
    """
    recording_id = edf_path.stem  # e.g. "chb01_03"
    output_path = output_dir / f"{recording_id}.npz"

    # Step 1: Verify annotation existence for this file
    if edf_path.name not in annotations.file_annotations:
        msg = f"Recording {edf_path.name} not found in summary for {subject_id}"
        logger.warning(msg)
        return {
            "recording": recording_id,
            "subject": subject_id,
            "split": split,
            "error_type": "missing_annotation",
            "error": msg,
        }

    file_annot = annotations.file_annotations[edf_path.name]

    # Step 2: Check existing file validation (only in non-dry-run mode)
    if not dry_run and output_path.exists():
        is_valid, reason, existing_stats = validate_existing_npz(
            output_path, expected_subject=subject_id, expected_split=split
        )
        if is_valid and existing_stats is not None:
            logger.info("SKIP (valid checkpoint exists): %s", output_path.name)
            return existing_stats
        else:
            logger.warning(
                "Invalid/corrupt existing checkpoint %s (%s). Re-extracting...",
                output_path.name, reason
            )

    logger.info("Processing %s ...", edf_path.name)
    t0 = time.time()

    # Step 3: Load EDF header
    try:
        raw = mne.io.read_raw_edf(str(edf_path), preload=False, verbose=False)
    except Exception as e:
        logger.warning("Failed to load header for %s: %s", edf_path.name, e)
        return {
            "recording": recording_id,
            "subject": subject_id,
            "split": split,
            "error_type": "read_failed",
            "error": str(e),
        }

    # Validate sampling rate
    sfreq = raw.info["sfreq"]
    if sfreq != SFREQ:
        msg = f"{edf_path.name} has sfreq={sfreq}, expected {SFREQ}"
        logger.warning(msg)
        return {
            "recording": recording_id,
            "subject": subject_id,
            "split": split,
            "error_type": "invalid_sfreq",
            "error": msg,
        }

    # Step 4: Load data & filter & select channels
    try:
        raw.load_data(verbose=False)
        raw.filter(FILTER_LOW, FILTER_HIGH, method="fir", verbose=False)
        data = select_23_channels(raw)
    except Exception as e:
        logger.warning("Channel/filter failure for %s: %s", edf_path.name, e)
        return {
            "recording": recording_id,
            "subject": subject_id,
            "split": split,
            "error_type": "montage_failed",
            "error": str(e),
        }

    # Step 5: Segmentation
    n_total_samples = data.shape[1]
    n_segments = n_total_samples // SAMPLES_PER_SEGMENT
    if n_segments == 0:
        msg = f"No complete 2-second segments in {edf_path.name}"
        logger.warning(msg)
        return {
            "recording": recording_id,
            "subject": subject_id,
            "split": split,
            "error_type": "zero_segments",
            "error": msg,
        }

    # Pre-identify segment labels using parsed summary intervals
    seizure_intervals = file_annot.seizure_intervals
    seg_labels = []
    for seg_idx in range(n_segments):
        start_sec = (seg_idx * SAMPLES_PER_SEGMENT) / SFREQ
        end_sec = ((seg_idx + 1) * SAMPLES_PER_SEGMENT) / SFREQ
        lbl = 0
        for interval in seizure_intervals:
            if start_sec < interval.end_seconds and interval.start_seconds < end_sec:
                lbl = 1
                break
        seg_labels.append(lbl)

    indices_to_extract = list(range(n_segments))
    if max_windows is not None and max_windows < n_segments:
        seiz_indices = [i for i, l in enumerate(seg_labels) if l == 1]
        non_indices = [i for i, l in enumerate(seg_labels) if l == 0]
        n_non = max(0, max_windows - len(seiz_indices))
        if len(non_indices) > n_non:
            step = len(non_indices) / max(n_non, 1)
            selected_non = [non_indices[int(i * step)] for i in range(n_non)]
        else:
            selected_non = non_indices
        indices_to_extract = sorted(seiz_indices + selected_non)

    # Step 6: Feature extraction
    X_parts, y_parts, t_parts = [], [], []
    for seg_idx in indices_to_extract:
        start_sample = seg_idx * SAMPLES_PER_SEGMENT
        end_sample = start_sample + SAMPLES_PER_SEGMENT
        segment = data[:, start_sample:end_sample]

        start_sec = start_sample / SFREQ
        label = seg_labels[seg_idx]

        if dry_run:
            X_parts.append(np.zeros(TOTAL_FEATURES, dtype=np.float32))
        else:
            feats = extract_621_features(segment, sfreq)
            X_parts.append(feats)

        y_parts.append(label)
        t_parts.append(np.float32(start_sec))

    X_arr = np.vstack(X_parts).astype(np.float32)
    y_arr = np.array(y_parts, dtype=np.int8)
    t_arr = np.array(t_parts, dtype=np.float32)
    n_seizure = int(np.sum(y_arr == 1))

    # Step 7: Atomic checkpoint write with unique temporary file (only when NOT dry-run)
    if not dry_run:
        unique_token = uuid.uuid4().hex[:8]
        tmp_path = output_dir / f"{recording_id}_{unique_token}.tmp.npz"

        np.savez_compressed(
            tmp_path,
            X=X_arr,
            y=y_arr,
            start_seconds=t_arr,
            feature_columns=FEATURE_COLUMNS,
            filename=np.str_(edf_path.name),
            subject=np.str_(subject_id),
            split=np.str_(split),
        )

        # Validate newly written file before replacement
        valid_written, v_reason, _ = validate_existing_npz(
            tmp_path, expected_subject=subject_id, expected_split=split
        )
        if not valid_written:
            if tmp_path.exists():
                tmp_path.unlink()
            raise RuntimeError(
                f"Generated file validation failed for {recording_id}: {v_reason}"
            )

        # Atomic replacement: rename tmp to target
        tmp_path.replace(output_path)

        logger.info(
            "Saved %s: %d windows (%d seizure, %d non-seizure) in %.1fs",
            output_path.name, len(y_arr), n_seizure, len(y_arr) - n_seizure,
            time.time() - t0,
        )

    return {
        "recording": recording_id,
        "subject": subject_id,
        "split": split,
        "patient_group": subject_id,
        "n_windows": len(y_arr),
        "n_seizure": n_seizure,
        "n_non_seizure": len(y_arr) - n_seizure,
        "skipped": False,
    }


# ─────────────────────────────────────────────────
# Main Builder Pipeline
# ─────────────────────────────────────────────────

def build_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    patient_splits: dict[str, str] | None = None,
    dry_run: bool = False,
    max_windows_per_file: int | None = None,
    max_files_per_patient: int | None = None,
) -> dict:
    """
    Build or audit the production NPZ dataset with patient-level isolation and integrity checks.
    When dry_run=True, executes in strictly read-only mode without modifying files.
    """
    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    if patient_splits is None:
        patient_splits = PATIENT_SPLITS

    logger.info("Initializing Dataset Builder...")
    logger.info("Source directory: %s", data_dir)
    logger.info("Output directory: %s", output_dir)
    logger.info("Mode: %s", "READ-ONLY DRY-RUN AUDIT" if dry_run else "FULL EXTRACTION")
    logger.info("Configured splits: %d patients", len(patient_splits))

    # Strict patient inventory check: require exactly chb01 through chb24
    discovered_patient_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir() and d.name.startswith("chb")])
    discovered_patient_names = {d.name for d in discovered_patient_dirs}

    missing_patients = sorted(EXPECTED_PATIENTS - discovered_patient_names)
    unexpected_patients = sorted(discovered_patient_names - EXPECTED_PATIENTS)

    if missing_patients:
        raise RuntimeError(
            f"Fatal Inventory Audit Error: Missing expected CHB-MIT patient folders: {missing_patients}"
        )
    if unexpected_patients:
        raise RuntimeError(
            f"Fatal Inventory Audit Error: Unexpected patient folders found in dataset: {unexpected_patients}"
        )

    # Validate that every expected patient has an explicit split assignment
    for p_name in sorted(EXPECTED_PATIENTS):
        if p_name not in patient_splits:
            raise ValueError(
                f"Missing split configuration for expected patient '{p_name}'."
            )

    all_eligible_recordings: list[dict] = []
    processed_count = 0
    skipped_count = 0
    failed_recordings: list[dict] = []
    missing_annotation_recordings: list[dict] = []

    split_counts = {
        "train": {"recordings": 0, "windows": 0, "seizure": 0, "non_seizure": 0},
        "val": {"recordings": 0, "windows": 0, "seizure": 0, "non_seizure": 0},
        "test": {"recordings": 0, "windows": 0, "seizure": 0, "non_seizure": 0},
    }

    patient_edf_inventory = {}

    for patient_dir in discovered_patient_dirs:
        subject_id = patient_dir.name
        split = patient_splits[subject_id]

        summary_path = discover_summary_file(patient_dir)
        if summary_path is None:
            raise RuntimeError(
                f"Fatal Audit Error: Missing summary file for required patient '{subject_id}'."
            )

        try:
            annotations = parse_summary_file(summary_path)
        except Exception as e:
            raise RuntimeError(
                f"Fatal Audit Error: Failed to parse summary annotations for patient '{subject_id}': {e}"
            ) from e

        edf_files = sorted(patient_dir.glob("*.edf"))
        patient_edf_inventory[subject_id] = len(edf_files)

        if max_files_per_patient is not None and max_files_per_patient > 0:
            edf_files = edf_files[:max_files_per_patient]

        logger.info(
            "Patient %s [%s]: %d EDF recordings discovered",
            subject_id, split, len(edf_files)
        )

        for edf_path in edf_files:
            try:
                stats = process_edf(
                    edf_path,
                    subject_id=subject_id,
                    split=split,
                    output_dir=output_dir,
                    annotations=annotations,
                    dry_run=dry_run,
                    max_windows=max_windows_per_file,
                )
            except Exception as exc:
                logger.error("Unhandled error processing %s: %s", edf_path.name, exc)
                stats = {
                    "recording": edf_path.stem,
                    "subject": subject_id,
                    "split": split,
                    "error_type": "unhandled_exception",
                    "error": str(exc),
                }

            if "error" in stats:
                if stats.get("error_type") == "missing_annotation":
                    missing_annotation_recordings.append(stats)
                else:
                    failed_recordings.append(stats)
            else:
                all_eligible_recordings.append(stats)
                if stats.get("skipped", False):
                    skipped_count += 1
                else:
                    processed_count += 1

                sp = stats["split"]
                split_counts[sp]["recordings"] += 1
                split_counts[sp]["windows"] += stats["n_windows"]
                split_counts[sp]["seizure"] += stats["n_seizure"]
                split_counts[sp]["non_seizure"] += stats["n_non_seizure"]

    total_windows = sum(s["n_windows"] for s in all_eligible_recordings)
    total_seizure = sum(s["n_seizure"] for s in all_eligible_recordings)
    total_discovered_edfs = sum(patient_edf_inventory.values())

    manifest_discrepancies = [
        {
            "subject": "chb07",
            "issue": (
                "Official RECORDS-WITH-SEIZURES lists chb07/chb07_18.edf, whereas official "
                "chb07-summary.txt explicitly lists chb07_18.edf with 0 seizures and chb07_19.edf with 1 seizure. "
                "The binary sidecar chb07_19.edf.seizures is also present on disk. "
                "The summary text file intervals were strictly used as the ground truth."
            ),
        },
        {
            "subject": "chb24",
            "issue": (
                "10 EDF files (chb24_02, 05, 08, 10, 12, 16, 18, 19, 20, 22) are present in raw chb24 and RECORDS, "
                "but are completely absent from chb24-summary.txt. "
                "Per safety rules, these recordings are treated as missing_annotations and rejected from automatic zero-labeling."
            ),
        },
    ]

    metadata = {
        "version": "3.0.0",
        "mode": "read_only_dry_run_audit" if dry_run else "production_extraction",
        "total_features": TOTAL_FEATURES,
        "n_channels": 23,
        "features_per_channel": N_FEATS_PER_CH,
        "patient_splits": patient_splits,
        "patient_edf_inventory": patient_edf_inventory,
        "inventory_metrics": {
            "total_patients_required": len(EXPECTED_PATIENTS),
            "total_patients_discovered": len(discovered_patient_dirs),
            "total_recordings_discovered": total_discovered_edfs,
            "total_recordings_eligible": len(all_eligible_recordings),
            "successfully_extracted": 0 if dry_run else processed_count,
            "skipped_valid_checkpoints": skipped_count,
            "failed_recordings": len(failed_recordings),
            "missing_annotation_recordings": len(missing_annotation_recordings),
            "total_windows": total_windows,
            "total_seizure_windows": total_seizure,
            "total_non_seizure_windows": total_windows - total_seizure,
        },
        "split_counts": split_counts,
        "manifest_discrepancies": manifest_discrepancies,
        "failed_recording_details": failed_recordings,
        "missing_annotation_details": missing_annotation_recordings,
        "segment_duration_seconds": SEGMENT_SECONDS,
        "sampling_frequency": SFREQ,
        "filter_low_hz": FILTER_LOW,
        "filter_high_hz": FILTER_HIGH,
        "channels": CHANNELS_23,
        "feature_columns": list(FEATURE_COLUMNS),
        "recordings": all_eligible_recordings,
    }

    if not dry_run:
        metadata_path = output_dir / "dataset_metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        logger.info("Dataset metadata written to: %s", metadata_path)
    else:
        logger.info("READ-ONLY AUDIT: No metadata file or NPZ outputs written to disk.")

    logger.info("=" * 60)
    logger.info("DATASET AUDIT / GENERATION SUMMARY")
    logger.info("Discovered EDFs: %d across %d patients", total_discovered_edfs, len(discovered_patient_dirs))
    logger.info("Eligible recordings: %d | Windows: %d (Seizure: %d, Non-seizure: %d)",
                len(all_eligible_recordings), total_windows, total_seizure, total_windows - total_seizure)
    logger.info("Extracted NPZ files: %d | Skipped valid checkpoints: %d",
                0 if dry_run else processed_count, skipped_count)
    logger.info("Montage / sfreq failures: %d | Missing annotations: %d",
                len(failed_recordings), len(missing_annotation_recordings))
    logger.info("Splits -> Train: %d recs (%d win) | Val: %d recs (%d win) | Test: %d recs (%d win)",
                split_counts["train"]["recordings"], split_counts["train"]["windows"],
                split_counts["val"]["recordings"], split_counts["val"]["windows"],
                split_counts["test"]["recordings"], split_counts["test"]["windows"])
    logger.info("=" * 60)

    return metadata


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

    parser = argparse.ArgumentParser(description="Build production NPZ feature dataset for v3.0.0")
    parser.add_argument("--dry-run", action="store_true", help="Validate without creating directories or writing any files")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="Path to raw extracted CHB-MIT directory")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Path to store staged v3.0.0 NPZs")
    parser.add_argument("--max-windows", type=int, default=None, help="Max windows per recording")
    parser.add_argument("--max-files", type=int, default=None, help="Max files per patient")
    args = parser.parse_args()

    build_dataset(
        data_dir=Path(args.data_dir),
        output_dir=Path(args.output_dir),
        dry_run=args.dry_run,
        max_windows_per_file=args.max_windows,
        max_files_per_patient=args.max_files,
    )


if __name__ == "__main__":
    main()
