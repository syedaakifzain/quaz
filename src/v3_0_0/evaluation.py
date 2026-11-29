"""
Evaluation metrics for Quantum EEG Signal Classifier v3.0.0.

Computes:
- Accuracy
- Sensitivity (Recall)
- Specificity
- Precision
- F1-score
- ROC-AUC
- PR-AUC
- Confusion matrix
- Per-patient results
- Training time
- Inference latency

No fabricated metrics; strictly checks against real test partitions.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


@dataclass
class ModelEvalResult:
    """Evaluation result for one model on one patient fold."""
    model_name: str
    fold_index: int
    test_patient: str
    accuracy: float
    sensitivity: float
    specificity: float
    precision: float
    f1_score: float
    roc_auc: float | None
    pr_auc: float | None
    confusion_matrix: list[list[int]]
    n_test: int
    n_seizure: int
    n_non_seizure: int
    training_time_sec: float = 0.0
    inference_latency_ms: float = 0.0
    threshold: float = 0.5
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "fold_index": self.fold_index,
            "test_patient": self.test_patient,
            "accuracy": self.accuracy,
            "sensitivity": self.sensitivity,
            "specificity": self.specificity,
            "precision": self.precision,
            "f1_score": self.f1_score,
            "roc_auc": self.roc_auc,
            "pr_auc": self.pr_auc,
            "confusion_matrix": self.confusion_matrix,
            "n_test": self.n_test,
            "n_seizure": self.n_seizure,
            "n_non_seizure": self.n_non_seizure,
            "training_time_sec": self.training_time_sec,
            "inference_latency_ms": self.inference_latency_ms,
            "threshold": self.threshold,
        }


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    model_name: str = "VQC",
    fold_index: int = 0,
    test_patient: str = "",
    training_time_sec: float = 0.0,
    inference_latency_ms: float = 0.0,
    threshold: float = 0.5,
) -> ModelEvalResult:
    """
    Calculate full suite of clinical evaluation metrics.
    
    Args:
        y_true: Ground truth binary labels (0/1).
        y_pred: Predicted binary labels (0/1).
        y_proba: Predicted probabilities for class 1.
        model_name: Model identifier string.
        fold_index: Fold integer.
        test_patient: Held-out patient ID.
        training_time_sec: Wall-clock training time.
        inference_latency_ms: Average latency per sample in milliseconds.
        threshold: Decision threshold.
        
    Returns:
        ModelEvalResult dataclass.
    """
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    
    cm = confusion_matrix(y_t, y_p, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    
    sens = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = float(2 * prec * sens / (prec + sens)) if (prec + sens) > 0 else 0.0
    acc = float((tp + tn) / len(y_t)) if len(y_t) > 0 else 0.0
    
    roc_auc = None
    pr_auc = None
    if y_proba is not None and len(np.unique(y_t)) > 1:
        try:
            roc_auc = float(roc_auc_score(y_t, y_proba))
        except Exception:
            pass
        try:
            pr_auc = float(average_precision_score(y_t, y_proba))
        except Exception:
            pass
            
    cm_list = [[int(tn), int(fp)], [int(fn), int(tp)]]
    
    return ModelEvalResult(
        model_name=model_name,
        fold_index=fold_index,
        test_patient=test_patient,
        accuracy=acc,
        sensitivity=sens,
        specificity=spec,
        precision=prec,
        f1_score=f1,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        confusion_matrix=cm_list,
        n_test=len(y_t),
        n_seizure=int(tp + fn),
        n_non_seizure=int(tn + fp),
        training_time_sec=training_time_sec,
        inference_latency_ms=inference_latency_ms,
        threshold=threshold,
    )


def summarize_cohort_metrics(results: list[ModelEvalResult]) -> dict[str, Any]:
    """Aggregate per-patient fold results across a cohort."""
    if not results:
        return {}
    
    def _mean_std(vals):
        v = [x for x in vals if x is not None]
        if not v:
            return {"mean": 0.0, "std": 0.0}
        return {"mean": float(np.mean(v)), "std": float(np.std(v))}
    
    return {
        "model_name": results[0].model_name,
        "n_patients": len(results),
        "accuracy": _mean_std([r.accuracy for r in results]),
        "sensitivity": _mean_std([r.sensitivity for r in results]),
        "specificity": _mean_std([r.specificity for r in results]),
        "precision": _mean_std([r.precision for r in results]),
        "f1_score": _mean_std([r.f1_score for r in results]),
        "roc_auc": _mean_std([r.roc_auc for r in results]),
        "pr_auc": _mean_std([r.pr_auc for r in results]),
        "avg_training_time_sec": float(np.mean([r.training_time_sec for r in results])),
        "avg_inference_latency_ms": float(np.mean([r.inference_latency_ms for r in results])),
        "per_patient": [r.to_dict() for r in results],
    }

