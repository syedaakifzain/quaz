"""
Hybrid quantum-classical VQC for v3.0.0.

Architecture:
  StandardScaler → PCA(n_qubits) → MinMaxScaler([0, π]) → ZZFeatureMap → RealAmplitudes → VQC
  
Hardware: CPU statevector / local shot-based simulation (no Aer required).
Qiskit: 2.5.1 | Qiskit-ML: 0.9.0

Configurable:
- 4 or 8 qubits
- circuit depth (reps)
- shots
- optimizer & max iterations
- fixed random seed
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import dill
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VQCConfig:
    """VQC hyperparameter configuration."""
    num_qubits: int = 4
    feature_map: str = "ZZFeatureMap"
    feature_map_reps: int = 2
    ansatz: str = "RealAmplitudes"
    ansatz_reps: int = 3
    entanglement: str = "full"
    optimizer: str = "COBYLA"
    max_iterations: int = 150
    random_seed: int = 42
    shots: int | None = None
    backend: str = "statevector"


def build_vqc(config: VQCConfig | None = None, num_qubits: int | None = None):
    """
    Build a Qiskit ML VQC for binary seizure classification.
    
    Supports 4-qubit and 8-qubit experiments seamlessly.
    Uses CPU statevector via Qiskit's built-in StatevectorSampler.
    
    Args:
        config: VQCConfig dataclass.
        num_qubits: Optional override for qubit count (e.g. 4 or 8).
    
    Returns:
        Untrained VQC instance.
    """
    if config is None:
        config = VQCConfig()
    
    n_qubits = num_qubits if num_qubits is not None else config.num_qubits
    
    from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
    from qiskit_machine_learning.algorithms import VQC
    from qiskit_machine_learning.optimizers import COBYLA
    
    feature_map = ZZFeatureMap(
        feature_dimension=n_qubits,
        reps=config.feature_map_reps,
        entanglement=config.entanglement,
    )
    
    ansatz = RealAmplitudes(
        num_qubits=n_qubits,
        reps=config.ansatz_reps,
        entanglement=config.entanglement,
    )
    
    optimizer = COBYLA(maxiter=config.max_iterations)
    
    vqc_kwargs: dict[str, Any] = {
        "feature_map": feature_map,
        "ansatz": ansatz,
        "optimizer": optimizer,
    }
    
    if config.shots is not None and config.shots > 0:
        try:
            from qiskit.primitives import StatevectorSampler
            vqc_kwargs["sampler"] = StatevectorSampler(default_shots=config.shots)
        except Exception as e:
            logger.warning("Could not set shots on sampler: %s", e)
            
    vqc = VQC(**vqc_kwargs)
    
    logger.info(
        "Built VQC: %d qubits, %s(reps=%d), %s(reps=%d), %s(maxiter=%d)",
        n_qubits,
        config.feature_map, config.feature_map_reps,
        config.ansatz, config.ansatz_reps,
        config.optimizer, config.max_iterations,
    )
    return vqc


def train_vqc(
    vqc,
    X_train: np.ndarray,
    y_train: np.ndarray,
    callback=None,
):
    """
    Train the VQC on quantum-scaled features [0, π].
    
    Args:
        vqc: VQC instance.
        X_train: Array of shape (n_samples, n_qubits), in range [0, π].
        y_train: Array of shape (n_samples,), labels 0 or 1.
        callback: Optional callback per iteration.
    
    Returns:
        Trained VQC instance.
    """
    logger.info("Training VQC on %d samples with %d features...", X_train.shape[0], X_train.shape[1])
    vqc.fit(X_train, y_train)
    logger.info("VQC training completed.")
    return vqc


def predict_proba_vqc(vqc, X: np.ndarray) -> np.ndarray:
    """Return positive-class (seizure) probabilities, shape (n,)."""
    proba = vqc.predict_proba(X)
    if proba.ndim == 2 and proba.shape[1] >= 2:
        return proba[:, 1]
    return proba.ravel()


def predict_vqc(vqc, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Return binary predictions using probability threshold."""
    proba = predict_proba_vqc(vqc, X)
    return (proba >= threshold).astype(int)


def extract_weights(vqc) -> np.ndarray | None:
    """Extract trained weights/parameters if available."""
    try:
        if hasattr(vqc, "weights"):
            return np.array(vqc.weights)
        if hasattr(vqc, "_fit_result") and hasattr(vqc._fit_result, "x"):
            return np.array(vqc._fit_result.x)
    except Exception:
        pass
    return None


def save_vqc(vqc, path: Path) -> None:
    """Save VQC model to file using dill."""
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".dill.tmp")
    with open(tmp, "wb") as f:
        dill.dump(vqc, f)
    os.replace(tmp, path)
    logger.info("VQC saved: %s", path)


def load_vqc(path: Path):
    """Load VQC model from file using dill."""
    with open(path, "rb") as f:
        vqc = dill.load(f)
    logger.info("VQC loaded: %s", path)
    return vqc
