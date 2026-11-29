"""
Preprocessing pipeline for v3.0.0: StandardScaler + PCA + MinMaxScaler([0, pi]).

CRITICAL: All transformers (scaler, PCA, quantum_scaler) are fitted exclusively on
training data. This module enforces that contract.
"""
from __future__ import annotations

import logging
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler

logger = logging.getLogger(__name__)

PI = 3.141592653589793


@dataclass
class FittedPreprocessor:
    """Container for fitted preprocessing objects (StandardScaler -> PCA -> MinMaxScaler)."""
    scaler: StandardScaler
    pca: PCA
    quantum_scaler: MinMaxScaler
    n_components: int
    explained_variance_ratio: list[float]
    total_explained_variance: float
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Apply scaler → PCA → quantum scaler transform. Never fits."""
        X_scaled = self.scaler.transform(X)
        X_pca = self.pca.transform(X_scaled)
        X_quantum = self.quantum_scaler.transform(X_pca)
        return X_quantum
    
    def transform_pca_only(self, X: np.ndarray) -> np.ndarray:
        """Apply scaler → PCA without quantum min-max scaling (e.g. for classical baselines)."""
        X_scaled = self.scaler.transform(X)
        return self.pca.transform(X_scaled)
    
    def save(self, path: Path) -> None:
        """Save to disk atomically."""
        import os
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(self, f)
        os.replace(tmp, path)
        logger.info("Preprocessor saved: %s", path)
    
    @classmethod
    def load(cls, path: Path) -> "FittedPreprocessor":
        """Load from disk."""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        logger.info("Preprocessor loaded: %s", path)
        return obj


def fit_preprocessor(
    X_train: np.ndarray,
    n_components: int = 4,
    quantum_range: tuple[float, float] = (0.0, PI),
) -> FittedPreprocessor:
    """
    Fit StandardScaler, PCA, and MinMaxScaler on training data only.
    
    Args:
        X_train: Training features (n_samples, n_features). MUST be training partition only.
        n_components: Number of PCA components (= number of qubits).
        quantum_range: Target range for quantum angle encoding, default (0, pi).
    
    Returns:
        FittedPreprocessor ready for transform-only use on val/test.
    """
    logger.info(
        "Fitting preprocessor on %d training samples, %d features → %d PCA components",
        X_train.shape[0], X_train.shape[1], n_components,
    )
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    logger.info("StandardScaler fitted.")
    
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    exp_var = pca.explained_variance_ratio_.tolist()
    total_ev = float(np.sum(pca.explained_variance_ratio_))
    
    logger.info(
        "PCA fitted: %d → %d components, explained variance = %.3f",
        X_train.shape[1], n_components, total_ev,
    )
    
    quantum_scaler = MinMaxScaler(feature_range=quantum_range)
    quantum_scaler.fit(X_pca)
    logger.info("MinMaxScaler fitted for quantum range [%.4f, %.4f].", quantum_range[0], quantum_range[1])
    
    return FittedPreprocessor(
        scaler=scaler,
        pca=pca,
        quantum_scaler=quantum_scaler,
        n_components=n_components,
        explained_variance_ratio=exp_var,
        total_explained_variance=total_ev,
    )
