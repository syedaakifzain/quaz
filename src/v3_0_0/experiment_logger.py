"""
Experiment logger for v3.0.0.

Records all experiments (including failed and interrupted runs) to
experiments/v3_0_0/<experiment_id>.json.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


class ExperimentLogger:
    """
    Logs experiment runs to JSON files.
    Each experiment gets its own file: experiments/v3_0_0/<experiment_id>.json
    """
    
    def __init__(self, experiments_dir: Path, experiment_id: str):
        self.experiments_dir = experiments_dir
        self.experiment_id = experiment_id
        self.log_path = experiments_dir / f"{experiment_id}.json"
        experiments_dir.mkdir(parents=True, exist_ok=True)
        self._data: dict = self._load_or_create()
    
    def _load_or_create(self) -> dict:
        if self.log_path.exists():
            try:
                return json.loads(self.log_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {
            "experiment_id": self.experiment_id,
            "version": "3.0.0",
            "created_at": datetime.now().isoformat(),
            "status": "STARTED",
            "config": {},
            "runs": [],
            "fold_results": [],
            "final_metrics": {},
        }
    
    def _save(self) -> None:
        self._data["last_updated"] = datetime.now().isoformat()
        tmp = self.log_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._data, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, self.log_path)
    
    def log_config(self, config: dict) -> None:
        self._data["config"] = config
        self._save()
    
    def log_run_start(self, run_info: dict) -> None:
        self._data["status"] = "RUNNING"
        self._data["runs"].append({
            "timestamp": datetime.now().isoformat(),
            "event": "RUN_STARTED",
            **run_info,
        })
        self._save()
    
    def log_fold_result(self, fold_index: int, test_patient: str, metrics: dict) -> None:
        self._data["fold_results"].append({
            "fold_index": fold_index,
            "test_patient": test_patient,
            "metrics": metrics,
            "timestamp": datetime.now().isoformat(),
        })
        self._save()
        logger.info(
            "Fold %d (%s): F1=%.4f, Sens=%.4f, Spec=%.4f",
            fold_index, test_patient,
            metrics.get("f1_score", 0), metrics.get("sensitivity", 0), metrics.get("specificity", 0)
        )
    
    def log_interrupted(self, reason: str = "user") -> None:
        self._data["status"] = "INTERRUPTED"
        self._data["runs"].append({
            "timestamp": datetime.now().isoformat(),
            "event": "INTERRUPTED",
            "reason": reason,
        })
        self._save()
    
    def log_completed(self, final_metrics: dict) -> None:
        self._data["status"] = "COMPLETED"
        self._data["final_metrics"] = final_metrics
        self._data["runs"].append({
            "timestamp": datetime.now().isoformat(),
            "event": "COMPLETED",
        })
        self._save()
    
    def log_error(self, error: str) -> None:
        self._data["status"] = "ERROR"
        self._data["runs"].append({
            "timestamp": datetime.now().isoformat(),
            "event": "ERROR",
            "error": error,
        })
        self._save()
    
    def get_summary(self) -> str:
        lines = [
            f"Experiment: {self.experiment_id}",
            f"Status: {self._data.get('status')}",
            f"Folds completed: {len(self._data.get('fold_results', []))}",
        ]
        for fr in self._data.get("fold_results", []):
            m = fr.get("metrics", {})
            lines.append(
                f"  Fold {fr['fold_index']} ({fr['test_patient']}): "
                f"F1={m.get('f1_score', 0):.4f} "
                f"Sens={m.get('sensitivity', 0):.4f} "
                f"AUC={m.get('roc_auc', 0):.4f}"
            )
        return "\n".join(lines)
