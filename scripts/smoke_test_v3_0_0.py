"""
Comprehensive Smoke Test Suite for Quantum EEG v3.0.0.

Tests:
1. Feature schema & extraction dimensions (621 features)
2. Dataset loading & patient metadata validation
3. Patient grouping & strict data leakage prevention
4. Preprocessing pipeline (StandardScaler -> PCA -> MinMaxScaler([0, pi]))
5. Quantum circuit construction (4-qubit and 8-qubit variants)
6. Quantum & classical model parameter initialization and fit
7. Checkpoint creation (atomic write)
8. Checkpoint restoration (atomic load)
9. Graceful stop signal verification
10. Model serialization & standalone inference predictor

Produces an explicit PASS/FAIL report.
Usage:
    python scripts/smoke_test_v3_0_0.py
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.v3_0_0.feature_extractor import (
    TOTAL_FEATURES,
    N_CHANNELS,
    N_FEATURES_PER_CHANNEL,
    extract_features_window,
    get_feature_columns,
)
from src.v3_0_0.dataset_loader import (
    EEGDataset,
    LOSOFold,
    create_loso_folds,
    undersample_majority,
)
from src.v3_0_0.preprocessing import fit_preprocessor, FittedPreprocessor
from src.v3_0_0.quantum_model import (
    VQCConfig,
    build_vqc,
    train_vqc,
    predict_proba_vqc,
    predict_vqc,
    save_vqc,
    load_vqc,
)
from src.v3_0_0.classical_baselines import (
    build_classical_baselines,
    train_classical_baselines,
    evaluate_model_predictions,
)
from src.v3_0_0.evaluation import compute_metrics, summarize_cohort_metrics
from src.v3_0_0.checkpoint_manager import (
    CheckpointManager,
    TrainingState,
    FoldCheckpoint,
)
from src.inference.predictor import QuantumEEGPredictor

logging.basicConfig(level=logging.ERROR)


class SmokeTestRunner:
    def __init__(self):
        self.results: list[tuple[str, bool, str]] = []
        self.temp_dir = Path(tempfile.mkdtemp(prefix="v3_smoke_test_"))
        
    def cleanup(self):
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test(self, name: str):
        def decorator(fn):
            try:
                t0 = time.perf_counter()
                fn()
                elapsed = time.perf_counter() - t0
                self.results.append((name, True, f"Passed in {elapsed*1000:.1f} ms"))
            except Exception as e:
                self.results.append((name, False, f"FAILED: {e}"))
            return fn
        return decorator

    def print_report(self) -> bool:
        print("\n" + "=" * 70)
        print(" QUANTUM EEG SIGNAL CLASSIFIER v3.0.0 — SMOKE TEST AUDIT REPORT")
        print("=" * 70)
        
        all_passed = True
        for name, passed, msg in self.results:
            status = "PASS" if passed else "FAIL"
            color = "\033[92m" if passed else "\033[91m"
            reset = "\033[0m"
            print(f"[{status:4s}] {name:48s} | {msg}")
            if not passed:
                all_passed = False
                
        print("=" * 70)
        if all_passed:
            print(" OVERALL AUDIT: ALL TESTS PASSED (10/10)")
        else:
            print(" OVERALL AUDIT: ONE OR MORE TESTS FAILED")
        print("=" * 70 + "\n")
        return all_passed


def run_all_tests() -> bool:
    runner = SmokeTestRunner()
    
    # ── Test 1: Feature Schema & Extraction ──
    @runner.test("1. Feature Schema & Dimensions (621 feats)")
    def t1():
        cols = get_feature_columns()
        assert len(cols) == 621, f"Expected 621 columns, got {len(cols)}"
        assert N_CHANNELS == 23, f"Expected 23 channels, got {N_CHANNELS}"
        assert N_FEATURES_PER_CHANNEL == 27, f"Expected 27 features/ch, got {N_FEATURES_PER_CHANNEL}"
        
        # Test extraction on synthetic window
        dummy_window = np.random.randn(23, 512).astype(np.float32)
        feats = extract_features_window(dummy_window, sfreq=256.0)
        assert feats.shape == (621,), f"Extracted feature shape {feats.shape} != (621,)"
        assert np.isfinite(feats).all(), "Features contain non-finite numbers"

    # ── Test 2: Dataset Loading & Validation ──
    @runner.test("2. Dataset Struct & In-Memory Representation")
    def t2():
        n_samples = 20
        ds = EEGDataset(
            X=np.random.randn(n_samples, 621).astype(np.float32),
            y=np.array([0, 1] * (n_samples // 2), dtype=np.int8),
            patient_groups=np.array(["chb01"] * 10 + ["chb02"] * 10),
            subjects=np.array(["chb01"] * 10 + ["chb02"] * 10),
            recording_ids=np.array([f"rec_{i}" for i in range(n_samples)]),
            splits=np.array(["train"] * 10 + ["test"] * 10),
            start_seconds=np.arange(n_samples, dtype=np.float32) * 2.0,
            feature_columns=get_feature_columns(),
        )
        assert ds.n_windows == 20
        assert ds.n_features == 621
        assert ds.unique_patients == ["chb01", "chb02"]
        assert ds.n_seizure == 10
        assert ds.n_non_seizure == 10

    # ── Test 3: Patient Grouping & Leakage Prevention ──
    @runner.test("3. Patient Grouping & Zero Data Leakage")
    def t3():
        ds = EEGDataset(
            X=np.random.randn(30, 621).astype(np.float32),
            y=np.array([0, 1] * 15, dtype=np.int8),
            patient_groups=np.array(["chb01"] * 10 + ["chb02"] * 10 + ["chb03"] * 10),
            subjects=np.array(["chb01"] * 10 + ["chb02"] * 10 + ["chb03"] * 10),
            recording_ids=np.array([f"rec_{i}" for i in range(30)]),
            splits=np.array(["train"] * 30),
            start_seconds=np.arange(30, dtype=np.float32),
            feature_columns=get_feature_columns(),
        )
        folds = create_loso_folds(ds)
        assert len(folds) == 3, f"Expected 3 folds, got {len(folds)}"
        for f in folds:
            assert f.leakage_check(), "Leakage detected between train and test recordings!"
            assert f.test_patient not in f.train_patients, "Test patient leaked into train patients!"

    # ── Test 4: Preprocessing (Strict Train-Only Fit) ──
    @runner.test("4. Preprocessing (StandardScaler -> PCA -> Quantum)")
    def t4():
        X_train = np.random.randn(50, 621).astype(np.float32) + 5.0
        X_test = np.random.randn(10, 621).astype(np.float32) + 5.0
        
        preproc = fit_preprocessor(X_train, n_components=4)
        assert preproc.n_components == 4
        assert len(preproc.explained_variance_ratio) == 4
        
        # Test transforms
        X_tr_q = preproc.transform(X_train)
        X_te_q = preproc.transform(X_test)
        assert X_tr_q.shape == (50, 4)
        assert X_te_q.shape == (10, 4)
        
        # Verify range in [0, pi] for train set
        assert X_tr_q.min() >= -1e-5 and X_tr_q.max() <= np.pi + 1e-5
        assert np.isfinite(X_te_q).all(), "Transformed test features are not finite"

    # ── Test 5: Quantum Circuit Construction (4Q & 8Q) ──
    @runner.test("5. Quantum Circuit Construction (4Q & 8Q)")
    def t5():
        vqc_4q = build_vqc(VQCConfig(num_qubits=4, max_iterations=5))
        assert vqc_4q.num_qubits == 4
        vqc_8q = build_vqc(VQCConfig(num_qubits=8, max_iterations=5))
        assert vqc_8q.num_qubits == 8

    # ── Test 6: Quantum & Classical Training Fit ──
    @runner.test("6. Quantum & Classical Model Fit & Latency")
    def t6():
        X_dummy = np.random.uniform(0, np.pi, (12, 4)).astype(np.float32)
        y_dummy = np.array([0, 1] * 6)
        
        # Train VQC
        vqc = build_vqc(VQCConfig(num_qubits=4, max_iterations=10))
        train_vqc(vqc, X_dummy, y_dummy)
        
        prob = predict_proba_vqc(vqc, X_dummy)
        assert prob.shape == (12,)
        preds = predict_vqc(vqc, X_dummy)
        assert preds.shape == (12,)
        
        # Baselines
        baselines = build_classical_baselines(random_seed=42)
        trained = train_classical_baselines(baselines, X_dummy, y_dummy)
        for b_name in ("logistic_regression", "svm", "random_forest"):
            assert b_name in trained
            yp, ypr, lat = evaluate_model_predictions(trained[b_name]["model"], X_dummy)
            assert len(yp) == 12

    # ── Test 7: Atomic Checkpoint Creation ──
    @runner.test("7. Atomic Checkpoint Creation")
    def t7():
        ckpt_dir = runner.temp_dir / "checkpoints"
        mgr = CheckpointManager(ckpt_dir, "test_exp")
        
        state = TrainingState(experiment_id="test_exp", config_hash="abcd1234")
        state.current_fold_index = 2
        state.completed_folds = [0, 1]
        mgr.save_state(state)
        
        assert mgr.state_path.exists()
        assert not mgr.state_path.with_suffix(".json.tmp").exists()

    # ── Test 8: Checkpoint Restoration ──
    @runner.test("8. Checkpoint Restoration After Interruption")
    def t8():
        ckpt_dir = runner.temp_dir / "checkpoints"
        mgr = CheckpointManager(ckpt_dir, "test_exp")
        loaded_state = mgr.load_state()
        assert loaded_state is not None
        assert loaded_state.experiment_id == "test_exp"
        assert loaded_state.current_fold_index == 2
        assert loaded_state.completed_folds == [0, 1]

    # ── Test 9: Graceful Stop Signal ──
    @runner.test("9. Graceful Stop Signal Detection")
    def t9():
        ckpt_dir = runner.temp_dir / "checkpoints"
        mgr = CheckpointManager(ckpt_dir, "test_exp")
        assert not mgr.stop_requested()
        mgr.request_stop()
        assert mgr.stop_requested()
        mgr.clear_stop_signal()
        assert not mgr.stop_requested()

    # ── Test 10: Model Serialization & Standalone Predictor ──
    @runner.test("10. Serialization & Standalone Predictor")
    def t10():
        model_dir = runner.temp_dir / "test_model_v3"
        model_dir.mkdir(parents=True, exist_ok=True)
        
        X_train = np.random.randn(20, 621).astype(np.float32)
        y_train = np.array([0, 1] * 10)
        
        preproc = fit_preprocessor(X_train, n_components=4)
        preproc.save(model_dir / "preprocessor.pkl")
        
        X_q = preproc.transform(X_train)
        vqc = build_vqc(VQCConfig(num_qubits=4, max_iterations=5))
        train_vqc(vqc, X_q, y_train)
        save_vqc(vqc, model_dir / "vqc_model.dill")
        
        meta = {"version": "3.0.0", "threshold": 0.5}
        (model_dir / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        
        # Test Standalone Predictor
        predictor = QuantumEEGPredictor(model_dir=model_dir)
        test_window = np.random.randn(621).astype(np.float32)
        res = predictor.predict(test_window)
        assert res["inference_status"] == "SUCCESS"
        assert res["predicted_class"] in (0, 1)
        assert 0.0 <= res["seizure_probability"] <= 1.0

    try:
        success = runner.print_report()
        return success
    finally:
        runner.cleanup()


if __name__ == "__main__":
    passed = run_all_tests()
    sys.exit(0 if passed else 1)
