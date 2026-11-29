"""
Training Engine for Quantum EEG Signal Classifier v3.0.0.

Hybrid Quantum-Classical Seizure Detection.
Hardware target: Intel Core i7-1255U CPU, 32GB RAM (CPU statevector execution).

Features:
  - Patient-grouped Leave-One-Out (LOSO) cross-validation
  - Zero data leakage (transformers fitted strictly on training partition)
  - VQC with ZZFeatureMap, RealAmplitudes, COBYLA optimizer
  - Classical baselines: Logistic Regression, SVM, Random Forest
  - Atomic checkpoints surviving interruptions, reboots, Antigravity closure
  - Graceful stop via `--stop` command

CLI usage:
  python train.py
  python train.py --resume
  python train.py --status
  python train.py --stop
  python train.py --config config/v3_0_0/training.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.v3_0_0.dataset_loader import load_dataset, create_loso_folds, undersample_majority
from src.v3_0_0.preprocessing import fit_preprocessor
from src.v3_0_0.quantum_model import VQCConfig, build_vqc, train_vqc, predict_proba_vqc, predict_vqc, extract_weights
from src.v3_0_0.classical_baselines import build_classical_baselines, train_classical_baselines, evaluate_model_predictions
from src.v3_0_0.evaluation import compute_metrics, summarize_cohort_metrics
from src.v3_0_0.checkpoint_manager import CheckpointManager, TrainingState, FoldCheckpoint
from src.v3_0_0.experiment_logger import ExperimentLogger

logger = logging.getLogger("v3_0_0.train")


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ]
    )


def load_yaml_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_config_hash(cfg: dict) -> str:
    s = json.dumps(cfg, sort_keys=True)
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def run_training(
    config_path: Path,
    resume: bool = False,
    experiment_id: str | None = None,
    max_folds: int | None = None,
):
    cfg = load_yaml_config(config_path)
    exp_id = experiment_id or f"v3_0_0_loso_{cfg['quantum_model']['num_qubits']}q"
    cfg_hash = compute_config_hash(cfg)
    
    checkpoint_dir = PROJECT_ROOT / cfg["artifacts"]["checkpoint_dir"]
    experiments_dir = PROJECT_ROOT / cfg["artifacts"]["experiments_dir"]
    models_dir = PROJECT_ROOT / cfg["artifacts"]["output_dir"]
    reports_dir = PROJECT_ROOT / cfg["artifacts"]["reports_dir"]
    
    ckpt_mgr = CheckpointManager(checkpoint_dir, exp_id)
    exp_logger = ExperimentLogger(experiments_dir, exp_id)
    exp_logger.log_config(cfg)
    
    if not resume:
        ckpt_mgr.clear_stop_signal()
        
    state = ckpt_mgr.load_state() if resume else None
    if state is None:
        state = TrainingState(
            experiment_id=exp_id,
            config_hash=cfg_hash,
            version=cfg["version"],
        )
        ckpt_mgr.save_state(state)
        logger.info("Initialized fresh training state for experiment: %s", exp_id)
    else:
        logger.info("Resuming training state: fold %d, %d folds completed",
                    state.current_fold_index, len(state.completed_folds))
                    
    exp_logger.log_run_start({
        "resume": resume,
        "completed_folds": state.completed_folds,
    })
    
    # ── Load Dataset ──
    features_dir = PROJECT_ROOT / cfg["dataset"]["features_dir"]
    meta_file = PROJECT_ROOT / cfg["dataset"]["metadata_file"]
    
    logger.info("Loading dataset from %s ...", features_dir)
    dataset = load_dataset(
        features_dir=features_dir,
        metadata_path=meta_file,
        expected_features=cfg["dataset"]["expected_features"],
        strict=True,
    )
    
    folds = create_loso_folds(dataset)
    if max_folds is not None:
        folds = folds[:max_folds]
    elif cfg["training"].get("max_outer_folds") is not None:
        folds = folds[:cfg["training"]["max_outer_folds"]]
        
    logger.info("Active cohort has %d patient-grouped LOSO folds.", len(folds))
    
    q_cfg = VQCConfig(
        num_qubits=cfg["quantum_model"]["num_qubits"],
        feature_map=cfg["quantum_model"]["feature_map"],
        feature_map_reps=cfg["quantum_model"]["feature_map_reps"],
        ansatz=cfg["quantum_model"]["ansatz"],
        ansatz_reps=cfg["quantum_model"]["ansatz_reps"],
        entanglement=cfg["quantum_model"]["entanglement"],
        optimizer=cfg["quantum_model"]["optimizer"],
        max_iterations=cfg["quantum_model"]["max_iterations"],
        random_seed=cfg["quantum_model"]["random_seed"],
        shots=cfg["quantum_model"].get("shots"),
        backend=cfg["quantum_model"]["backend"],
    )
    
    vqc_fold_results = []
    baseline_fold_results = {
        "logistic_regression": [],
        "svm": [],
        "random_forest": [],
    }
    
    overall_start_time = time.time()
    
    # ── Fold Loop ──
    for fold in folds:
        fold_idx = fold.fold_index
        
        # Check if fold already completed
        if fold_idx in state.completed_folds:
            saved_fc = ckpt_mgr.load_fold_state(fold_idx)
            if saved_fc is not None and saved_fc.metrics:
                logger.info("Fold %d (%s) already completed. Skipping.", fold_idx, fold.test_patient)
                if "vqc" in saved_fc.metrics:
                    vqc_fold_results.append(saved_fc.metrics["vqc"])
                for b_name in baseline_fold_results:
                    if b_name in saved_fc.metrics:
                        baseline_fold_results[b_name].append(saved_fc.metrics[b_name])
                continue
                
        # Check graceful stop
        if ckpt_mgr.stop_requested():
            logger.warning("Stop signal detected! Gracefully halting training.")
            state.last_updated = datetime.now().isoformat()
            state.total_training_seconds += (time.time() - overall_start_time)
            ckpt_mgr.save_state(state)
            exp_logger.log_interrupted(reason="CLI stop signal")
            print("\n[STOPPED] Training gracefully paused. Resume anytime with: python train.py --resume")
            sys.exit(0)
            
        logger.info("=" * 60)
        logger.info("STARTING FOLD %d: Test Patient = %s", fold_idx, fold.test_patient)
        logger.info("Train Patients: %s", fold.train_patients)
        logger.info("Train windows: %d | Test windows: %d", fold.n_train, fold.n_test)
        logger.info("=" * 60)
        
        state.current_fold_index = fold_idx
        ckpt_mgr.save_state(state)
        
        # 1. Fit Preprocessor exclusively on X_train (Leakage Prevention)
        preprocessor = fit_preprocessor(fold.X_train, n_components=q_cfg.num_qubits)
        ckpt_mgr.save_preprocessor(fold_idx, preprocessor)
        
        # 2. Balance Training Partition
        X_train_bal, y_train_bal = undersample_majority(
            fold.X_train, fold.y_train,
            ratio=cfg["balancing"]["ratio"],
            random_seed=cfg["balancing"]["random_seed"],
        )
        
        # 3. Transform features
        # For VQC: StandardScaler -> PCA -> MinMaxScaler([0, pi])
        X_train_q = preprocessor.transform(X_train_bal)
        X_test_q = preprocessor.transform(fold.X_test)
        
        # For Classical: StandardScaler -> PCA (unbounded)
        X_train_pca = preprocessor.transform_pca_only(X_train_bal)
        X_test_pca = preprocessor.transform_pca_only(fold.X_test)
        
        fold_metrics_dict = {}
        
        # 4. Train VQC
        logger.info("Training VQC on Fold %d ...", fold_idx)
        vqc = build_vqc(q_cfg, num_qubits=q_cfg.num_qubits)
        t_vqc_start = time.perf_counter()
        train_vqc(vqc, X_train_q, y_train_bal)
        vqc_train_time = time.perf_counter() - t_vqc_start
        
        # Evaluate VQC
        t_lat_start = time.perf_counter()
        y_proba_vqc = predict_proba_vqc(vqc, X_test_q)
        vqc_pred_time = time.perf_counter() - t_lat_start
        vqc_latency_ms = (vqc_pred_time / max(len(X_test_q), 1)) * 1000.0
        
        y_pred_vqc = (y_proba_vqc >= 0.5).astype(int)
        vqc_metrics = compute_metrics(
            y_true=fold.y_test,
            y_pred=y_pred_vqc,
            y_proba=y_proba_vqc,
            model_name="VQC",
            fold_index=fold_idx,
            test_patient=fold.test_patient,
            training_time_sec=vqc_train_time,
            inference_latency_ms=vqc_latency_ms,
            threshold=0.5,
        )
        vqc_fold_results.append(vqc_metrics.to_dict())
        fold_metrics_dict["vqc"] = vqc_metrics.to_dict()
        
        # Save VQC artifacts for fold
        ckpt_mgr.save_vqc_model(fold_idx, vqc)
        vqc_w = extract_weights(vqc)
        if vqc_w is not None:
            ckpt_mgr.save_vqc_weights(fold_idx, vqc_w)
            
        # 5. Classical Baselines
        baselines = build_classical_baselines(random_seed=cfg["random_seed"])
        trained_baselines = train_classical_baselines(baselines, X_train_pca, y_train_bal)
        
        classical_models_to_save = {}
        for b_name, b_info in trained_baselines.items():
            b_model = b_info["model"]
            b_time = b_info["train_time_sec"]
            classical_models_to_save[b_name] = b_model
            
            y_pred_b, y_proba_b, b_lat = evaluate_model_predictions(b_model, X_test_pca)
            b_metrics = compute_metrics(
                y_true=fold.y_test,
                y_pred=y_pred_b,
                y_proba=y_proba_b,
                model_name=b_name,
                fold_index=fold_idx,
                test_patient=fold.test_patient,
                training_time_sec=b_time,
                inference_latency_ms=b_lat,
                threshold=0.5,
            )
            baseline_fold_results[b_name].append(b_metrics.to_dict())
            fold_metrics_dict[b_name] = b_metrics.to_dict()
            
        ckpt_mgr.save_classical_models(fold_idx, classical_models_to_save)
        
        # 6. Mark Fold Completed Atomically
        fold_ckpt = FoldCheckpoint(
            fold_index=fold_idx,
            test_patient=fold.test_patient,
            train_patients=fold.train_patients,
            status="COMPLETED",
            vqc_weights=vqc_w.tolist() if vqc_w is not None else None,
            preprocessor_path=f"fold_{fold_idx}/preprocessor.pkl",
            metrics=fold_metrics_dict,
            completed_at=datetime.now().isoformat(),
        )
        ckpt_mgr.save_fold_state(fold_ckpt)
        
        state.completed_folds.append(fold_idx)
        state.last_updated = datetime.now().isoformat()
        ckpt_mgr.save_state(state)
        
        exp_logger.log_fold_result(fold_idx, fold.test_patient, vqc_metrics.to_dict())
        logger.info("Fold %d checkpoint securely written and confirmed.", fold_idx)
        
    # ── Final Production Model (Trained on entire cohort) ──
    logger.info("=" * 60)
    logger.info("TRAINING FINAL PRODUCTION MODEL ON ENTIRE COHORT")
    logger.info("=" * 60)
    
    prod_preprocessor = fit_preprocessor(dataset.X, n_components=q_cfg.num_qubits)
    X_all_bal, y_all_bal = undersample_majority(
        dataset.X, dataset.y,
        ratio=cfg["balancing"]["ratio"],
        random_seed=cfg["balancing"]["random_seed"],
    )
    X_prod_q = prod_preprocessor.transform(X_all_bal)
    X_prod_pca = prod_preprocessor.transform_pca_only(X_all_bal)
    
    prod_vqc = build_vqc(q_cfg, num_qubits=q_cfg.num_qubits)
    train_vqc(prod_vqc, X_prod_q, y_all_bal)
    
    prod_baselines = build_classical_baselines(random_seed=cfg["random_seed"])
    prod_trained_baselines = train_classical_baselines(prod_baselines, X_prod_pca, y_all_bal)
    prod_classical_dict = {k: v["model"] for k, v in prod_trained_baselines.items()}
    
    # Summaries
    from src.v3_0_0.evaluation import ModelEvalResult
    def dicts_to_results(d_list):
        return [ModelEvalResult(**d) for d in d_list]
        
    vqc_cohort = summarize_cohort_metrics(dicts_to_results(vqc_fold_results))
    baseline_cohorts = {
        b_name: summarize_cohort_metrics(dicts_to_results(b_list))
        for b_name, b_list in baseline_fold_results.items()
    }
    
    total_time = time.time() - overall_start_time
    state.total_training_seconds += total_time
    
    prod_metadata = {
        "version": "3.0.0",
        "experiment_id": exp_id,
        "created_at": datetime.now().isoformat(),
        "total_training_time_seconds": state.total_training_seconds,
        "patients_trained": dataset.unique_patients,
        "total_windows": dataset.n_windows,
        "threshold": 0.5,
        "evaluation_summary": {
            "vqc": vqc_cohort,
            "baselines": baseline_cohorts,
        }
    }
    
    # Save to both checkpoints production and models/v3_0_0
    ckpt_mgr.save_production_model(prod_preprocessor, prod_vqc, prod_classical_dict, prod_metadata)
    
    models_dir.mkdir(parents=True, exist_ok=True)
    prod_preprocessor.save(models_dir / "preprocessor.pkl")
    from src.v3_0_0.quantum_model import save_vqc
    save_vqc(prod_vqc, models_dir / "vqc_model.dill")
    from src.v3_0_0.classical_baselines import save_classical_models
    save_classical_models(prod_classical_dict, models_dir / "classical_models.pkl")
    (models_dir / "metadata.json").write_text(json.dumps(prod_metadata, indent=2), encoding="utf-8")
    
    # Write report
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_file = reports_dir / f"training_report_{exp_id}.json"
    report_file.write_text(json.dumps(prod_metadata, indent=2), encoding="utf-8")
    
    exp_logger.log_completed(prod_metadata)
    
    logger.info("=" * 60)
    logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    logger.info("Model artifacts saved to: %s", models_dir)
    logger.info("Training report: %s", report_file)
    logger.info("Total elapsed: %.1f seconds", total_time)
    logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Quantum EEG v3.0.0 Training Engine")
    parser.add_argument("--resume", action="store_true", help="Resume training from latest checkpoint")
    parser.add_argument("--status", action="store_true", help="Print current checkpoint status")
    parser.add_argument("--stop", action="store_true", help="Gracefully request training loop to stop")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "v3_0_0" / "training.yaml"), help="Config file")
    parser.add_argument("--experiment-id", default=None, help="Experiment identifier")
    parser.add_argument("--max-folds", type=int, default=None, help="Limit number of folds (for testing)")
    args = parser.parse_args()
    
    cfg = load_yaml_config(Path(args.config))
    exp_id = args.experiment_id or f"v3_0_0_loso_{cfg['quantum_model']['num_qubits']}q"
    checkpoint_dir = PROJECT_ROOT / cfg["artifacts"]["checkpoint_dir"]
    
    ckpt_mgr = CheckpointManager(checkpoint_dir, exp_id)
    
    if args.status:
        state = ckpt_mgr.load_state()
        print("=" * 50)
        print("QUANTUM EEG v3.0.0 — CHECKPOINT STATUS")
        print("=" * 50)
        print(ckpt_mgr.status_report(state))
        print("=" * 50)
        sys.exit(0)
        
    if args.stop:
        ckpt_mgr.request_stop()
        print(f"[STOP] Graceful stop requested for experiment '{exp_id}'.")
        print("Active training process will finish current iteration/fold and exit safely.")
        sys.exit(0)
        
    setup_logging()
    run_training(
        config_path=Path(args.config),
        resume=args.resume,
        experiment_id=args.experiment_id,
        max_folds=args.max_folds,
    )


if __name__ == "__main__":
    main()

