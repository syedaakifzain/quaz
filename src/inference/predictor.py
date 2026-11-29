"""
Standalone Inference Predictor for Quantum EEG v3.0.0.

Loads the fitted v3.0.0 model package (StandardScaler, PCA, MinMaxScaler, VQC)
and performs inference on raw 621-dimensional EEG features.

Provides:
  - predict(features) -> dict with class, proba, version, status
  - predict_proba(features) -> np.ndarray probabilities
"""
from __future__ import annotations

import json
import logging
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import dill
import numpy as np

logger = logging.getLogger(__name__)

EXPECTED_FEATURE_DIM = 621
DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "v3_0_0"


@dataclass
class InferenceResult:
    """Inference output per window or batch."""
    predicted_class: int | list[int]
    seizure_probability: float | list[float]
    model_version: str
    inference_status: str
    threshold: float
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "seizure_probability": self.seizure_probability,
            "model_version": self.model_version,
            "inference_status": self.inference_status,
            "threshold": self.threshold,
        }


class QuantumEEGPredictor:
    """
    Production predictor for Quantum EEG Signal Classifier v3.0.0.
    
    Encapsulates:
      1. Input validation (must be 621 features, finite floats)
      2. Fitted StandardScaler -> PCA -> MinMaxScaler
      3. Trained VQC evaluation
      4. Decision thresholding
    """
    
    def __init__(self, model_dir: Path | str | None = None):
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
        self.version = "3.0.0"
        self.preprocessor = None
        self.vqc = None
        self.metadata = {}
        self.threshold = 0.5
        self._loaded = False
        
        self._load_model_package()
        
    def _load_model_package(self) -> None:
        """Load preprocessor, VQC, and metadata from model directory."""
        if not self.model_dir.exists():
            logger.warning("Model directory does not exist: %s. Predictor uninitialized.", self.model_dir)
            return
            
        preprocessor_path = self.model_dir / "preprocessor.pkl"
        vqc_path = self.model_dir / "vqc_model.dill"
        metadata_path = self.model_dir / "metadata.json"
        
        if not (preprocessor_path.exists() and vqc_path.exists()):
            # Also check if it's in production subdirectory
            prod_dir = self.model_dir / "production"
            if (prod_dir / "preprocessor.pkl").exists() and (prod_dir / "vqc_model.dill").exists():
                preprocessor_path = prod_dir / "preprocessor.pkl"
                vqc_path = prod_dir / "vqc_model.dill"
                metadata_path = prod_dir / "metadata.json"
            else:
                logger.warning("Required artifact files not found in %s", self.model_dir)
                return
                
        try:
            with open(preprocessor_path, "rb") as f:
                self.preprocessor = pickle.load(f)
            with open(vqc_path, "rb") as f:
                self.vqc = dill.load(f)
                
            if metadata_path.exists():
                self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                self.version = self.metadata.get("version", "3.0.0")
                self.threshold = float(self.metadata.get("threshold", 0.5))
                
            self._loaded = True
            logger.info("Successfully loaded v3.0.0 model package from %s", self.model_dir)
        except Exception as e:
            logger.error("Failed to load model package from %s: %s", self.model_dir, e)
            raise RuntimeError(f"Error loading model package: {e}") from e

    def _validate_features(self, features: np.ndarray) -> np.ndarray:
        """Validate input features array."""
        feats = np.asarray(features, dtype=np.float32)
        if feats.ndim == 1:
            feats = feats.reshape(1, -1)
            
        if feats.ndim != 2:
            raise ValueError(f"Features must be 2D or 1D array, got shape {features.shape}")
            
        if feats.shape[1] != EXPECTED_FEATURE_DIM:
            raise ValueError(
                f"Feature dimension mismatch: expected {EXPECTED_FEATURE_DIM} features, "
                f"got {feats.shape[1]}"
            )
            
        if not np.isfinite(feats).all():
            raise ValueError("Input features contain non-finite values (NaN or Inf).")
            
        return feats

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """
        Compute positive-class (seizure) probabilities for input features.
        
        Args:
            features: Array of shape (n_samples, 621) or (621,).
            
        Returns:
            np.ndarray of shape (n_samples,) with seizure probabilities.
        """
        if not self._loaded:
            raise RuntimeError("Model package is not loaded. Cannot run inference.")
            
        feats = self._validate_features(features)
        
        # Exact training preprocessing pipeline:
        # StandardScaler -> PCA -> MinMaxScaler([0, pi])
        X_quantum = self.preprocessor.transform(feats)
        
        # Evaluate with VQC
        raw_proba = self.vqc.predict_proba(X_quantum)
        if raw_proba.ndim == 2 and raw_proba.shape[1] >= 2:
            return raw_proba[:, 1]
        return raw_proba.ravel()

    def predict(self, features: np.ndarray, threshold: float | None = None) -> dict[str, Any]:
        """
        Predict seizure vs non-seizure for 621-dimensional input features.
        
        Args:
            features: Array of shape (n_samples, 621) or (621,).
            threshold: Optional threshold override.
            
        Returns:
            Dictionary with:
              - predicted_class: int or list[int]
              - seizure_probability: float or list[float]
              - model_version: str
              - inference_status: str ("SUCCESS" or error)
              - threshold: float
        """
        th = threshold if threshold is not None else self.threshold
        try:
            probas = self.predict_proba(features)
            preds = (probas >= th).astype(int)
            
            if len(preds) == 1:
                pred_out = int(preds[0])
                prob_out = float(probas[0])
            else:
                pred_out = preds.tolist()
                prob_out = [float(p) for p in probas]
                
            res = InferenceResult(
                predicted_class=pred_out,
                seizure_probability=prob_out,
                model_version=self.version,
                inference_status="SUCCESS",
                threshold=th,
            )
            return res.to_dict()
        except Exception as e:
            logger.error("Inference failed: %s", e)
            return {
                "predicted_class": -1,
                "seizure_probability": 0.0,
                "model_version": self.version,
                "inference_status": f"FAILED: {str(e)}",
                "threshold": th,
            }

