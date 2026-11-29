# Quantum EEG Signal Classifier v3.0.0
## Hybrid Quantum-Classical Seizure Detection — Windows Local Engine

### Overview
Version 3.0.0 provides a standalone, production-ready Hybrid Quantum-Classical seizure detection engine running on local Windows hardware (Intel Core i7-1255U CPU, 32 GB RAM).

Architecture:
- **EEG Input**: 23 standard CHB-MIT channels, 2-second windows (512 samples @ 256 Hz)
- **Feature Extraction**: 27 statistical, spectral, and non-linear features per channel = **621 features**
- **Leakage Prevention**: Patient-grouped Leave-One-Subject-Out (LOSO) cross-validation
- **Classical Preprocessing**: StandardScaler → PCA(4) → MinMaxScaler([0, π]) fitted **strictly on training partitions**
- **Quantum Classifier**: 4-qubit (or 8-qubit) Variational Quantum Classifier (VQC) with `ZZFeatureMap` (reps=2) and `RealAmplitudes` ansatz (reps=3)
- **Execution Backend**: CPU statevector execution via Qiskit's built-in StatevectorSampler (no cloud / no external Aer binary required)
- **Classical Baselines**: Logistic Regression, Support Vector Machine (RBF kernel), Random Forest
- **Persistence & Checkpoints**: Fully atomic checkpoints surviving manual cancellation, reboots, and Antigravity IDE restarts

---

## 1. Quick Start (Windows PowerShell)

All commands are run from the project root (`z:\Quantum-EEG-Signal-Classifier`):

```powershell
# Activate local environment
Set-Location z:\Quantum-EEG-Signal-Classifier
.\.venv\Scripts\Activate.ps1
```

### Run the Smoke Test Suite (10/10 Verification)
```powershell
python scripts/smoke_test_v3_0_0.py
```

### Build or Expand the 621-Feature NPZ Dataset
```powershell
# Extract real features from available CHB-MIT EDF recordings
python src/v3_0_0/npz_builder.py

# Or dry-run to validate annotations without feature extraction
python src/v3_0_0/npz_builder.py --dry-run
```

### Start Training
```powershell
# Start patient-grouped LOSO training
python train.py

# Checkpoint status
python train.py --status

# Resume training from latest checkpoint after interruption
python train.py --resume

# Request graceful stop (saves state and exits cleanly)
python train.py --stop
```

---

## 2. Standalone Inference Usage

```python
import numpy as np
from src.inference.predictor import QuantumEEGPredictor

# Initialize standalone predictor (loads models/v3_0_0)
predictor = QuantumEEGPredictor()

# Pass a 621-dimensional EEG feature window
features = np.random.randn(621).astype(np.float32)

# Get predictions
result = predictor.predict(features)
print("Predicted Class:", result["predicted_class"])        # 0 = non-seizure, 1 = seizure
print("Seizure Probability:", result["seizure_probability"]) # [0.0, 1.0]
print("Model Version:", result["model_version"])            # 3.0.0
print("Status:", result["inference_status"])                # SUCCESS
```

---

## 3. Directory Layout

- `config/v3_0_0/` — YAML configurations (`training.yaml`, `features.yaml`)
- `src/v3_0_0/` — Core engine:
  - `feature_extractor.py` — 23-channel × 27-feature (621 total) extractor
  - `npz_builder.py` — EDF-to-NPZ pipeline with seizure annotation parser
  - `dataset_loader.py` — Patient-grouped LOSO split manager with zero data leakage
  - `preprocessing.py` — Train-only StandardScaler + PCA + MinMaxScaler container
  - `quantum_model.py` — Qiskit ML VQC with CPU statevector backend
  - `classical_baselines.py` — Logistic Regression, SVM, and Random Forest models
  - `evaluation.py` — Clinical metrics calculation & cohort aggregation
  - `checkpoint_manager.py` — Atomic checkpoints surviving interruption & reboots
  - `experiment_logger.py` — Complete experiment audit trail
- `src/inference/predictor.py` — Standalone inference predictor
- `models/v3_0_0/` — Final production model export package
- `checkpoints/v3_0_0/` — Atomic fold & state checkpoints
- `reports/v3_0_0/` — Full evaluation & metrics reports

