"""
23-channel, 621-feature EEG feature extractor for v3.0.0.

27 features per channel × 23 channels = 621 total features.

Feature order per channel (deterministic):
  0  wavelet_approx_energy    - sum(approx_coeffs**2)
  1  wavelet_detail1_energy   - sum(detail_level1_coeffs**2)
  2  wavelet_detail2_energy   - sum(detail_level2_coeffs**2)
  3  wavelet_detail3_energy   - sum(detail_level3_coeffs**2)
  4  wavelet_detail4_energy   - sum(detail_level4_coeffs**2)
  5  wavelet_detail5_energy   - sum(detail_level5_coeffs**2)
  6  shannon_entropy          - histogram-based Shannon entropy
  7  log_energy_entropy       - sum(log(x**2))
  8  sample_entropy           - approximate sample entropy
  9  permutation_entropy      - ordinal pattern entropy (m=3)
  10 delta_power              - Welch PSD 0.5-4 Hz relative power
  11 theta_power              - Welch PSD 4-8 Hz relative power
  12 alpha_power              - Welch PSD 8-13 Hz relative power
  13 beta_power               - Welch PSD 13-30 Hz relative power
  14 gamma_power              - Welch PSD 30-40 Hz relative power
  15 delta_relative_power     - delta / total power
  16 theta_relative_power     - theta / total power
  17 alpha_relative_power     - alpha / total power
  18 beta_relative_power      - beta / total power
  19 gamma_relative_power     - gamma / total power
  20 hjorth_activity          - variance of signal
  21 hjorth_mobility          - std(dx)/std(x)
  22 hjorth_complexity        - mobility(dx)/mobility(x)
  23 mean_absolute_value      - mean(|x|)
  24 rms_amplitude            - sqrt(mean(x**2))
  25 zero_crossing_rate       - rate of sign changes
  26 kurtosis                 - scipy.stats.kurtosis
"""

from __future__ import annotations

import logging
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import pywt
from scipy import signal as sp_signal
from scipy.special import entr
from scipy.stats import kurtosis as scipy_kurtosis

logger = logging.getLogger(__name__)

_EPS = 1e-12
_TRAPZ = getattr(np, "trapezoid", getattr(np, "trapz", None))

# 23 CHB-MIT standard channels (names must match EDF channel names after normalization)
CHANNELS_23 = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
    "P7-T7", "T7-FT9", "FT9-FT10", "FT10-T8", "T8-P8",
]

FEATURE_NAMES_PER_CHANNEL = [
    "wavelet_approx_energy",
    "wavelet_detail1_energy",
    "wavelet_detail2_energy",
    "wavelet_detail3_energy",
    "wavelet_detail4_energy",
    "wavelet_detail5_energy",
    "shannon_entropy",
    "log_energy_entropy",
    "sample_entropy",
    "permutation_entropy",
    "delta_power",
    "theta_power",
    "alpha_power",
    "beta_power",
    "gamma_power",
    "delta_relative_power",
    "theta_relative_power",
    "alpha_relative_power",
    "beta_relative_power",
    "gamma_relative_power",
    "hjorth_activity",
    "hjorth_mobility",
    "hjorth_complexity",
    "mean_absolute_value",
    "rms_amplitude",
    "zero_crossing_rate",
    "kurtosis",
]

N_CHANNELS = 23
N_FEATURES_PER_CHANNEL = 27  # len(FEATURE_NAMES_PER_CHANNEL)
TOTAL_FEATURES = N_CHANNELS * N_FEATURES_PER_CHANNEL  # = 621

WAVELET_NAME = "db4"
WAVELET_LEVEL = 5
SFREQ_DEFAULT = 256.0
SEGMENT_SECONDS = 2.0

# Build deterministic column name list
FEATURE_COLUMNS: list[str] = [
    f"{ch}__{feat}"
    for ch, feat in product(CHANNELS_23, FEATURE_NAMES_PER_CHANNEL)
]
assert len(FEATURE_COLUMNS) == TOTAL_FEATURES


# ---------------------------------------------------------------------------
# Individual feature functions
# ---------------------------------------------------------------------------

def _wavelet_energies(segment: np.ndarray) -> list[float]:
    """Return [approx_energy, detail5, detail4, detail3, detail2, detail1] energies."""
    coeffs = pywt.wavedec(segment, WAVELET_NAME, level=WAVELET_LEVEL)
    # coeffs[0]=approx, coeffs[1]=detail_level5, ..., coeffs[5]=detail_level1
    return [float(np.sum(c ** 2)) for c in coeffs]  # len = 6


def _shannon_entropy(segment: np.ndarray) -> float:
    hist, _ = np.histogram(segment, bins=64, density=True)
    hist = hist[hist > 0]
    p = hist / (hist.sum() + _EPS)
    return float(-np.sum(p * np.log2(p + _EPS)))


def _log_energy_entropy(segment: np.ndarray) -> float:
    sq = segment ** 2
    sq = sq[sq > _EPS]
    return float(np.sum(np.log(sq))) if len(sq) > 0 else 0.0


def _sample_entropy(segment: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
    """Approximate Sample Entropy — O(N) approximation using sliding windows."""
    n = len(segment)
    if n < 2 * m + 1:
        return 0.0
    r = r_factor * np.std(segment)
    if r < _EPS:
        return 0.0

    # Count template matches for m and m+1
    def _count(m_len: int) -> int:
        count = 0
        templates = np.array([segment[i:i + m_len] for i in range(n - m_len)])
        for i in range(len(templates)):
            diffs = np.max(np.abs(templates - templates[i]), axis=1)
            # Exclude self-match
            count += np.sum(diffs < r) - 1
        return max(count, 1)

    b = _count(m)
    a = _count(m + 1)
    return float(-np.log(a / b)) if b > 0 and a > 0 else 0.0


def _permutation_entropy(segment: np.ndarray, m: int = 3, tau: int = 1) -> float:
    """Permutation entropy with ordinal pattern of length m."""
    n = len(segment)
    n_patterns = n - (m - 1) * tau
    if n_patterns <= 0:
        return 0.0
    patterns = np.array([segment[i:i + m * tau:tau] for i in range(n_patterns)])
    ranks = np.argsort(np.argsort(patterns, axis=1), axis=1)
    keys = [tuple(r) for r in ranks]
    counts = Counter(keys)
    total = sum(counts.values())
    probs = np.array([v / total for v in counts.values()])
    return float(-np.sum(probs * np.log2(probs + _EPS)))


def _band_powers(segment: np.ndarray, sfreq: float) -> dict[str, float]:
    """Return absolute and relative power in EEG frequency bands."""
    nperseg = min(len(segment), int(sfreq * 2))
    if nperseg < 4:
        zeros = dict(delta=0., theta=0., alpha=0., beta=0., gamma=0.)
        zeros.update({f"{k}_rel": 0. for k in zeros})
        return zeros
    freqs, psd = sp_signal.welch(segment, fs=sfreq, nperseg=nperseg)
    total = float(_TRAPZ(psd, freqs)) + _EPS
    bands = {
        "delta": (0.5, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta": (13, 30),
        "gamma": (30, 40),
    }
    result: dict[str, float] = {}
    for name, (lo, hi) in bands.items():
        mask = (freqs >= lo) & (freqs <= hi)
        p = float(_TRAPZ(psd[mask], freqs[mask]))
        result[name] = p
        result[f"{name}_rel"] = p / total
    return result


def _hjorth(segment: np.ndarray) -> tuple[float, float, float]:
    """Return (activity, mobility, complexity)."""
    activity = float(np.var(segment))
    dx = np.diff(segment)
    std_x = np.std(segment) + _EPS
    std_dx = np.std(dx) + _EPS
    mobility = std_dx / std_x
    ddx = np.diff(dx)
    std_ddx = np.std(ddx) + _EPS
    complexity = (std_ddx / std_dx) / (mobility + _EPS)
    return float(activity), float(mobility), float(complexity)


def _zero_crossing_rate(segment: np.ndarray) -> float:
    return float(np.sum(np.diff(np.sign(segment)) != 0) / len(segment))


# ---------------------------------------------------------------------------
# Per-channel and per-window extraction
# ---------------------------------------------------------------------------

def extract_features_one_channel(
    signal: np.ndarray, sfreq: float = SFREQ_DEFAULT
) -> np.ndarray:
    """Extract 27 features from one channel segment. Returns shape (27,)."""
    feats: list[float] = []

    # 0-5: wavelet energies (6)
    wav_energies = _wavelet_energies(signal)
    feats.extend(wav_energies)  # [approx, d5, d4, d3, d2, d1]

    # 6: shannon entropy
    feats.append(_shannon_entropy(signal))

    # 7: log energy entropy
    feats.append(_log_energy_entropy(signal))

    # 8: sample entropy (fast approximation — run on a 128-sample subset for speed)
    sub = signal[:min(128, len(signal))]
    feats.append(_sample_entropy(sub, m=2, r_factor=0.2))

    # 9: permutation entropy
    feats.append(_permutation_entropy(signal, m=3))

    # 10-19: band powers (5 absolute + 5 relative)
    bp = _band_powers(signal, sfreq)
    for band in ("delta", "theta", "alpha", "beta", "gamma"):
        feats.append(bp[band])
    for band in ("delta", "theta", "alpha", "beta", "gamma"):
        feats.append(bp[f"{band}_rel"])

    # 20-22: Hjorth parameters
    act, mob, comp = _hjorth(signal)
    feats.extend([act, mob, comp])

    # 23: mean absolute value
    feats.append(float(np.mean(np.abs(signal))))

    # 24: RMS amplitude
    feats.append(float(np.sqrt(np.mean(signal ** 2))))

    # 25: zero crossing rate
    feats.append(_zero_crossing_rate(signal))

    # 26: kurtosis
    feats.append(float(scipy_kurtosis(signal)))

    vec = np.array(feats, dtype=np.float64)
    # Replace non-finite values with 0
    bad = ~np.isfinite(vec)
    if bad.any():
        logger.debug("Non-finite features replaced with 0: indices %s", np.where(bad)[0])
        vec[bad] = 0.0
    return vec


def extract_features_window(
    window_data: np.ndarray, sfreq: float = SFREQ_DEFAULT
) -> np.ndarray:
    """
    Extract 621 features from one EEG window.

    Args:
        window_data: shape (23, n_samples) — 23-channel EEG segment
        sfreq: sampling frequency

    Returns:
        1D array of shape (621,), dtype float32
    """
    assert window_data.shape[0] == N_CHANNELS, (
        f"Expected 23 channels, got {window_data.shape[0]}"
    )
    all_feats = []
    for ch_idx in range(N_CHANNELS):
        ch_feats = extract_features_one_channel(window_data[ch_idx], sfreq)
        all_feats.append(ch_feats)
    combined = np.concatenate(all_feats).astype(np.float32)
    assert combined.shape == (TOTAL_FEATURES,), (
        f"Feature shape mismatch: {combined.shape}"
    )
    return combined


def get_feature_columns() -> np.ndarray:
    """Return the canonical 621-element feature column name array."""
    return np.array(FEATURE_COLUMNS, dtype=str)
