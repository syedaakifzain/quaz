"""FastAPI backend server for Quantum EEG Signal Classifier.

Exposes REST endpoints for health status, EDF file analysis, and demo analysis.
Uses existing InferenceService pipeline without altering model weights or thresholds.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Union

import numpy as np
from fastapi import Body, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from inference.pipeline import InferenceService
from src.v2_1_0.inference import QuantumEEGInferenceV210

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api")

# Workspace root
BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODEL_VERSION = "v1_3_0"

# Singleton InferenceService instance
inference_service: InferenceService | None = None

# Singleton QuantumEEGInferenceV210 instance
v210_model: QuantumEEGInferenceV210 | None = None


def startup_event():
    global inference_service, v210_model
    try:
        logger.info("Initializing InferenceService with model %s from %s...", MODEL_VERSION, MODELS_DIR)
        inference_service = InferenceService(artifacts_dir=MODELS_DIR, model_version=MODEL_VERSION)
        logger.info("InferenceService initialized successfully (threshold=%.2f)", inference_service.threshold)
    except Exception as e:
        logger.error("Failed to initialize InferenceService: %s", e, exc_info=True)

    try:
        v210_dir = MODELS_DIR / "v2_1_0"
        logger.info("Initializing QuantumEEGInferenceV210 from %s...", v210_dir)
        v210_model = QuantumEEGInferenceV210(model_dir=v210_dir)
        logger.info("QuantumEEGInferenceV210 initialized successfully (version=%s)", v210_model.metadata.get("version", "2.1.0"))
    except Exception as e:
        logger.error("Failed to initialize QuantumEEGInferenceV210: %s", e, exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    startup_event()
    yield


app = FastAPI(
    title="Quantum EEG Signal Classifier API",
    description="Backend API providing real VQC inference on EEG recordings",
    version="1.3.0",
    lifespan=lifespan,
)

# Enable CORS for Vite dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def get_root() -> dict[str, Any]:
    """Root endpoint for status check and API discovery."""
    return {
        "status": "online",
        "service": "Quantum EEG Signal Classifier API",
        "version": "2.1.0",
        "endpoints": {
            "v210_health": "/api/v2.1.0/health",
            "v210_analyze": "/api/v2.1.0/analyze-features",
            "v130_health": "/api/health",
            "v130_analyze": "/api/analyze",
            "docs": "/docs",
        },
    }


@app.get("/api/health")
def get_health() -> dict[str, Any]:
    """Return backend status and loaded model metadata."""
    if inference_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference service not initialized",
        )
    
    meta = inference_service.metadata
    return {
        "status": "ok",
        "model_version": inference_service.model_version,
        "classifier": meta.get("classifier", "VQC"),
        "threshold": inference_service.threshold,
        "qubits": meta.get("qubits", 4),
        "features_before_pca": meta.get("feature_count_before_pca", 20),
        "pca_components": meta.get("selected_pca_dim", 4),
        "channels": inference_service.feature_config.channels,
        "segment_duration_seconds": inference_service.feature_config.segment_duration_seconds,
        "sampling_frequency": 256.0,
    }


@app.post("/api/analyze")
async def analyze_edf(file: UploadFile = File(...)) -> dict[str, Any]:
    """Run real VQC inference on uploaded EDF file."""
    if inference_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference service not initialized",
        )

    filename = file.filename or ""
    if not filename.lower().endswith(".edf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file format. Only European Data Format (.edf) files are supported.",
        )

    # Save to temp file
    suffix = Path(filename).suffix
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
        temp_path = Path(temp_file.name)
        try:
            shutil.copyfileobj(file.file, temp_file)
        except Exception as e:
            logger.error("Failed to save uploaded file: %s", e)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to process uploaded file: {str(e)}",
            )

    try:
        logger.info("Running inference on uploaded file: %s (temp: %s)", filename, temp_path)
        analysis_result = inference_service.predict(temp_path)
        result_dict = asdict(analysis_result)
        # Ensure original filename is presented
        result_dict["recording_name"] = filename
        return result_dict
    except Exception as e:
        logger.error("Inference failure for %s: %s", filename, e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference pipeline execution error: {str(e)}",
        )
    finally:
        if temp_path.exists():
            try:
                os.remove(temp_path)
            except Exception:
                pass


@app.post("/api/analyze-demo")
def analyze_demo() -> dict[str, Any]:
    """Run real VQC inference on demo EDF file (test_data/chb06_01.edf)."""
    if inference_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference service not initialized",
        )

    # Check available demo files
    demo_files = [
        BASE_DIR / "test_data" / "chb06_01.edf",
        BASE_DIR / "test_data" / "chb07_01.edf",
    ]
    
    demo_path = None
    for df in demo_files:
        if df.exists():
            demo_path = df
            break
            
    if demo_path is None:
        raise HTTPException(
            status_code=status.HTTP_444_NOT_FOUND if hasattr(status, "HTTP_444_NOT_FOUND") else 404,
            detail="Demo EDF recording not found in test_data directory",
        )

    try:
        logger.info("Executing demo inference on %s", demo_path)
        analysis_result = inference_service.predict(demo_path)
        return asdict(analysis_result)
    except Exception as e:
        logger.error("Demo inference failed: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Demo inference error: {str(e)}",
        )


# ==============================================================================
# Quantum EEG v2.1.0 Endpoints
# ==============================================================================

class FeatureAnalysisRequest(BaseModel):
    features: Union[list[float], list[list[float]]] = Field(
        ...,
        description="Single 621-dimensional feature vector or batch of (N, 621) feature vectors",
    )


@app.get("/api/v2.1.0/health")
def get_health_v210() -> dict[str, Any]:
    """Return backend status and loaded v2.1.0 model metadata."""
    if v210_model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Quantum EEG v2.1.0 inference service not initialized",
        )

    meta = v210_model.metadata
    return {
        "status": "ok",
        "model_version": meta.get("version", "2.1.0"),
        "classifier": meta.get("classifier", "VQC"),
        "qubits": meta.get("qubits", 4),
        "features_before_pca": meta.get("input_features", 621),
        "pca_components": meta.get("quantum_features", 4),
        "patient_count": meta.get("patient_count", 24),
        "patients": meta.get("patients", []),
        "shots": meta.get("shots", 256),
        "quantum_weights_count": len(v210_model.weights),
        "feature_map": meta.get("feature_map", "ZZFeatureMap"),
        "ansatz": meta.get("ansatz", "RealAmplitudes"),
        "run_id": meta.get("run_id", "v2_1_0_final_all_patients"),
        "dataset": meta.get("dataset", "CHB-MIT"),
    }


@app.post("/api/v2.1.0/analyze-features")
async def analyze_features_v210(
    request: Union[FeatureAnalysisRequest, list[float], list[list[float]]] = Body(...),
) -> dict[str, Any]:
    """Run real VQC v2.1.0 inference on 621-feature EEG representation.
    
    Accepts either:
    - JSON object: {"features": [f0, f1, ..., f620]} or {"features": [[...], [...]]}
    - Raw JSON array: [f0, f1, ..., f620] or [[...], [...]]
    """
    if v210_model is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Quantum EEG v2.1.0 inference service not initialized",
        )

    # Extract raw features list
    if isinstance(request, FeatureAnalysisRequest):
        raw = request.features
    else:
        raw = request

    if not raw:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Features payload cannot be empty",
        )

    # Convert to float numpy array
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (ValueError, TypeError) as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid feature values: could not convert elements to float ({str(e)})",
        )

    # Check finite values (reject NaN / Inf)
    if not np.isfinite(arr).all():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Input features contain NaN or infinity values",
        )

    # Validate shape
    if arr.ndim == 1:
        if arr.shape[0] != 621:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid feature dimensions: expected 621 features, got {arr.shape[0]}",
            )
        is_batch = False
        arr = arr.reshape(1, -1)
    elif arr.ndim == 2:
        if arr.shape[0] == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Batch cannot be empty",
            )
        if arr.shape[1] != 621:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid feature dimensions: expected 621 features per sample, got {arr.shape[1]}",
            )
        is_batch = True
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid feature array dimensions: expected 1D or 2D array, got {arr.ndim}D",
        )

    # Execute inference
    start_time = time.perf_counter()
    try:
        if not is_batch:
            res = v210_model.predict_one(arr)
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return {
                "status": "ok",
                "model_version": "2.1.0",
                "sample_count": 1,
                "prediction": res["prediction"],
                "label": res["label"],
                "probabilities": res["probabilities"],
                "processing_time_ms": round(elapsed_ms, 2),
            }
        else:
            probs = v210_model.predict_proba(arr)
            preds = np.argmax(probs, axis=1)
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            batch_results = [
                {
                    "sample_index": idx,
                    "prediction": int(p),
                    "label": "seizure" if p == 1 else "non_seizure",
                    "probabilities": {
                        "non_seizure": float(pr[0]),
                        "seizure": float(pr[1]),
                    },
                }
                for idx, (p, pr) in enumerate(zip(preds, probs))
            ]
            response: dict[str, Any] = {
                "status": "ok",
                "model_version": "2.1.0",
                "sample_count": len(batch_results),
                "predictions": batch_results,
                "processing_time_ms": round(elapsed_ms, 2),
            }
            if len(batch_results) == 1:
                response["prediction"] = batch_results[0]["prediction"]
                response["label"] = batch_results[0]["label"]
                response["probabilities"] = batch_results[0]["probabilities"]
            return response
    except Exception as e:
        logger.error("v2.1.0 quantum inference failed: %s", e, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Quantum inference execution error: {str(e)}",
        )
