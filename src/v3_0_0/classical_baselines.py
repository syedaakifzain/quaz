"""
Classical baseline models for v3.0.0 comparison.

Models:
  - Logistic Regression
  - Support Vector Machine (RBF kernel, probability estimates)
  - Random Forest Classifier

Trained on the exact same patient-grouped training splits (using PCA features or raw features),
and evaluated on the exact same held-out patient splits.
"""
from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

logger = logging.getLogger(__name__)


def build_classical_baselines(random_seed: int = 42) -> dict[str, Any]:
    """Build untrained classical baseline classifiers."""
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=random_seed,
            class_weight="balanced",
            C=1.0,
        ),
        "svm": SVC(
            kernel="rbf",
            probability=True,
            random_state=random_seed,
            class_weight="balanced",
            C=1.0,
            gamma="scale",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=100,
            random_state=random_seed,
            class_weight="balanced",
            n_jobs=1,  # Windows safe
        ),
    }


def train_classical_baselines(
    models: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """
    Train each baseline model and record training time.
    
    Returns:
        dict: name -> {"model": fitted_model, "train_time_sec": float}
    """
    results = {}
    for name, model in models.items():
        logger.info("Training classical baseline: %s...", name)
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        logger.info("%s trained in %.2f s", name, elapsed)
        results[name] = {
            "model": model,
            "train_time_sec": elapsed,
        }
    return results


def evaluate_model_predictions(
    model: Any,
    X_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Generate predictions, probabilities, and measure inference latency.
    
    Returns:
        (y_pred, y_proba, latency_ms_per_sample)
    """
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    elapsed = time.perf_counter() - t0
    
    latency_ms = (elapsed / max(len(X_test), 1)) * 1000.0
    
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            y_proba = proba[:, 1]
        else:
            y_proba = proba.ravel()
    else:
        y_proba = y_pred.astype(float)
        
    return y_pred, y_proba, latency_ms


def save_classical_models(models: dict, path: Path) -> None:
    """Save dictionary of models to disk."""
    import os
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pkl.tmp")
    with open(tmp, "wb") as f:
        pickle.dump(models, f)
    os.replace(tmp, path)


def load_classical_models(path: Path) -> dict:
    """Load dictionary of models from disk."""
    with open(path, "rb") as f:
        return pickle.load(f)
