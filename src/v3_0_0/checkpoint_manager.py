"""
Atomic checkpoint manager for v3.0.0 training.

Survives: manual interruption, Antigravity closure, process termination, laptop restart.

Checkpoint protocol:
  1. Write to <name>.ckpt.tmp (temp file)
  2. Validate the temp file is complete (non-zero size)
  3. Atomically rename to <name>.ckpt (final)
  4. NEVER overwrite a valid checkpoint before its replacement is confirmed written

Resume protocol:
  - On startup, scan checkpoint directory for the latest valid checkpoint
  - Restore all state from checkpoint
  - Continue from the saved iteration
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import shutil
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

CHECKPOINT_VERSION = "3.0.0"
STOP_SIGNAL_FILE = "STOP_REQUESTED"


# ─────────────────────────────────────────────────
# State Dataclasses
# ─────────────────────────────────────────────────

@dataclass
class TrainingState:
    """Complete serializable training state."""
    # Identity
    experiment_id: str
    config_hash: str
    version: str = CHECKPOINT_VERSION
    
    # Progress
    current_fold_index: int = 0
    current_iteration: int = 0
    completed_folds: list[int] = field(default_factory=list)
    
    # Best metrics
    best_val_f1: float = 0.0
    best_val_sensitivity: float = 0.0
    best_threshold: float = 0.5
    
    # Training history (fold_index → list of iteration metric dicts)
    training_history: dict[str, list[dict]] = field(default_factory=dict)
    
    # Timing
    created_at: str = field(default_factory=lambda: datetime.now().isoformat())
    last_updated: str = field(default_factory=lambda: datetime.now().isoformat())
    total_training_seconds: float = 0.0
    
    def to_dict(self) -> dict:
        d = asdict(self)
        d["last_updated"] = datetime.now().isoformat()
        return d
    
    @classmethod
    def from_dict(cls, d: dict) -> "TrainingState":
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in d.items() if k in valid_keys}
        return cls(**filtered)


@dataclass
class FoldCheckpoint:
    """State for a single LOSO fold."""
    fold_index: int
    test_patient: str
    train_patients: list[str]
    status: str = "IN_PROGRESS"  # IN_PROGRESS | COMPLETED
    
    # Quantum parameters (serialized as list)
    vqc_weights: list[float] | None = None
    
    # Classical model paths (relative to checkpoint dir)
    preprocessor_path: str | None = None
    
    # Metrics
    metrics: dict = field(default_factory=dict)
    
    # Timing
    started_at: str = field(default_factory=lambda: datetime.now().isoformat())
    completed_at: str | None = None
    
    # Iteration tracking
    last_iteration: int = 0
    iterations_completed: int = 0


# ─────────────────────────────────────────────────
# Checkpoint Manager
# ─────────────────────────────────────────────────

class CheckpointManager:
    """
    Atomic checkpoint manager.
    
    Directory layout:
        checkpoints/v3_0_0/<experiment_id>/
            training_state.json          ← overall progress
            fold_<N>/
                fold_state.json          ← fold-level metadata
                preprocessor.pkl         ← fitted scaler + PCA + quantum_scaler
                vqc_weights.npy          ← quantum parameter array
                classical_models.pkl     ← trained sklearn baselines
    """
    
    def __init__(self, checkpoint_dir: Path, experiment_id: str):
        self.checkpoint_dir = checkpoint_dir / experiment_id
        self.experiment_id = experiment_id
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.checkpoint_dir / "training_state.json"
        self._stop_signal = self.checkpoint_dir / STOP_SIGNAL_FILE
        logger.info("CheckpointManager initialized: %s", self.checkpoint_dir)
    
    # ── Stop Signal ──
    
    def request_stop(self) -> None:
        """Write a stop signal file. The training loop polls this."""
        self._stop_signal.write_text(datetime.now().isoformat(), encoding="utf-8")
        logger.info("Stop signal written: %s", self._stop_signal)
    
    def stop_requested(self) -> bool:
        """Check if a graceful stop has been requested."""
        return self._stop_signal.exists()
    
    def clear_stop_signal(self) -> None:
        """Remove the stop signal (call at start of fresh training run)."""
        if self._stop_signal.exists():
            self._stop_signal.unlink()
            logger.info("Stop signal cleared.")
    
    # ── Training State ──
    
    def save_state(self, state: TrainingState) -> None:
        """Atomically save training state JSON."""
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(state.to_dict(), indent=2), encoding="utf-8"
        )
        if tmp.stat().st_size == 0:
            raise RuntimeError("Training state write produced empty file!")
        os.replace(tmp, self.state_path)
        logger.debug("Training state saved (fold=%d, iter=%d)",
                     state.current_fold_index, state.current_iteration)
    
    def load_state(self) -> TrainingState | None:
        """Load existing training state, or return None if none exists."""
        if not self.state_path.exists():
            return None
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            state = TrainingState.from_dict(data)
            logger.info("Loaded training state: fold=%d, completed=%s",
                        state.current_fold_index, state.completed_folds)
            return state
        except Exception as e:
            logger.warning("Failed to load training state: %s", e)
            return None
    
    # ── Fold Checkpoints ──
    
    def fold_dir(self, fold_index: int) -> Path:
        d = self.checkpoint_dir / f"fold_{fold_index}"
        d.mkdir(parents=True, exist_ok=True)
        return d
    
    def save_fold_state(self, fold: FoldCheckpoint) -> None:
        """Atomically save fold state JSON."""
        fdir = self.fold_dir(fold.fold_index)
        path = fdir / "fold_state.json"
        tmp = path.with_suffix(".json.tmp")
        d = asdict(fold)
        tmp.write_text(json.dumps(d, indent=2), encoding="utf-8")
        if tmp.stat().st_size == 0:
            raise RuntimeError("Fold state write produced empty file!")
        os.replace(tmp, path)
    
    def load_fold_state(self, fold_index: int) -> FoldCheckpoint | None:
        """Load fold state if it exists and is COMPLETED."""
        path = self.fold_dir(fold_index) / "fold_state.json"
        if not path.exists():
            return None
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            fc = FoldCheckpoint(**{k: v for k, v in d.items() 
                                   if k in FoldCheckpoint.__dataclass_fields__})
            if fc.status != "COMPLETED":
                logger.info("Fold %d checkpoint exists but status=%s", fold_index, fc.status)
                return None
            logger.info("Fold %d checkpoint loaded (COMPLETED)", fold_index)
            return fc
        except Exception as e:
            logger.warning("Failed to load fold %d checkpoint: %s", fold_index, e)
            return None
    
    def save_preprocessor(self, fold_index: int, preprocessor) -> Path:
        """Save fitted preprocessor for a fold atomically."""
        fdir = self.fold_dir(fold_index)
        path = fdir / "preprocessor.pkl"
        tmp = path.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(preprocessor, f)
        os.replace(tmp, path)
        logger.info("Preprocessor saved: fold_%d/preprocessor.pkl", fold_index)
        return path
    
    def load_preprocessor(self, fold_index: int):
        """Load preprocessor for a fold."""
        path = self.fold_dir(fold_index) / "preprocessor.pkl"
        if not path.exists():
            return None
        with open(path, "rb") as f:
            return pickle.load(f)
    
    def save_vqc_model(self, fold_index: int, vqc) -> Path:
        """Save VQC model instance atomically using dill/pickle."""
        import dill
        fdir = self.fold_dir(fold_index)
        path = fdir / "vqc_model.dill"
        tmp = path.with_suffix(".dill.tmp")
        with open(tmp, "wb") as f:
            dill.dump(vqc, f)
        os.replace(tmp, path)
        return path
        
    def load_vqc_model(self, fold_index: int):
        """Load VQC model for a fold."""
        import dill
        path = self.fold_dir(fold_index) / "vqc_model.dill"
        if not path.exists():
            return None
        with open(path, "rb") as f:
            return dill.load(f)

    def save_vqc_weights(self, fold_index: int, weights: np.ndarray) -> Path:
        """Save VQC parameter weights atomically."""
        fdir = self.fold_dir(fold_index)
        path = fdir / "vqc_weights.npy"
        tmp = fdir / "vqc_weights_tmp.npy"
        np.save(tmp, weights)
        os.replace(tmp, path)
        logger.info("VQC weights saved: fold_%d/vqc_weights.npy", fold_index)
        return path
    
    def load_vqc_weights(self, fold_index: int) -> np.ndarray | None:
        """Load VQC weights for a fold."""
        path = self.fold_dir(fold_index) / "vqc_weights.npy"
        if not path.exists():
            return None
        return np.load(path)
    
    def save_classical_models(self, fold_index: int, models: dict) -> Path:
        """Save classical baseline models atomically."""
        fdir = self.fold_dir(fold_index)
        path = fdir / "classical_models.pkl"
        tmp = path.with_suffix(".pkl.tmp")
        with open(tmp, "wb") as f:
            pickle.dump(models, f)
        os.replace(tmp, path)
        logger.info("Classical models saved: fold_%d/classical_models.pkl", fold_index)
        return path
    
    def load_classical_models(self, fold_index: int) -> dict | None:
        """Load classical models for a fold."""
        path = self.fold_dir(fold_index) / "classical_models.pkl"
        if not path.exists():
            return None
        with open(path, "rb") as f:
            return pickle.load(f)
    
    def save_production_model(self, preprocessor, vqc, classical_models: dict, metadata: dict) -> Path:
        """Save the final production model package."""
        import dill
        prod_dir = self.checkpoint_dir / "production"
        tmp_dir = self.checkpoint_dir / "production_tmp"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        
        with open(tmp_dir / "preprocessor.pkl", "wb") as f:
            pickle.dump(preprocessor, f)
        with open(tmp_dir / "vqc_model.dill", "wb") as f:
            dill.dump(vqc, f)
        with open(tmp_dir / "classical_models.pkl", "wb") as f:
            pickle.dump(classical_models, f)
        (tmp_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        
        if prod_dir.exists():
            shutil.rmtree(prod_dir)
        shutil.move(str(tmp_dir), str(prod_dir))
        logger.info("Production model saved: %s", prod_dir)
        return prod_dir
    
    def status_report(self, state: TrainingState | None) -> str:
        """Return a human-readable status string."""
        if state is None:
            return "No checkpoint found — training has not started."
        lines = [
            f"Experiment: {state.experiment_id}",
            f"Version: {state.version}",
            f"Created: {state.created_at}",
            f"Last updated: {state.last_updated}",
            f"Current fold: {state.current_fold_index}",
            f"Current iteration: {state.current_iteration}",
            f"Completed folds: {state.completed_folds}",
            f"Best val F1: {state.best_val_f1:.4f}",
            f"Stop requested: {self.stop_requested()}",
            f"Total training time: {state.total_training_seconds:.1f}s",
        ]
        return "\n".join(lines)
