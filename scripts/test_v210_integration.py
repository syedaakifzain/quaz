"""Integration test suite for Quantum EEG Classifier v2.1.0 integration.
Tests:
1. v2.1.0 model direct loading and inference
2. FastAPI app startup and lifespan
3. GET /api/v2.1.0/health
4. POST /api/v2.1.0/analyze-features with valid single 621-dim sample (dict format)
5. POST /api/v2.1.0/analyze-features with valid single 621-dim sample (bare list format)
6. POST /api/v2.1.0/analyze-features with valid batch of 2 samples
7. POST /api/v2.1.0/analyze-features rejection of 20-dim features (400)
8. POST /api/v2.1.0/analyze-features rejection of NaN values (400)
9. POST /api/v2.1.0/analyze-features rejection of empty input (400)
10. GET /api/health (v1.3.0 health preserved)
"""

import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from fastapi.testclient import TestClient

def p(msg):
    print(msg, flush=True)

def main():
    p("=================================================================")
    p("Testing Quantum EEG Classifier v2.1.0 Integration")
    p("=================================================================")

    # Test 1: Direct model loading
    p("\n[Test 1] Testing QuantumEEGInferenceV210 direct loading...")
    from src.v2_1_0.inference import QuantumEEGInferenceV210
    model = QuantumEEGInferenceV210()
    assert model.metadata["version"] == "2.1.0"
    assert model.weights.shape == (8,)
    assert model.standard_scaler.n_features_in_ == 621
    p("  -> Direct model loaded successfully.")

    # Test 2: FastAPI TestClient with lifespan
    p("\n[Test 2] Initializing FastAPI TestClient with lifespan...")
    from api.main import app
    with TestClient(app) as client:
        # Test 3: v2.1.0 health endpoint
        p("\n[Test 3] Testing GET /api/v2.1.0/health...")
        res = client.get("/api/v2.1.0/health")
        assert res.status_code == 200, f"Expected 200, got {res.status_code}: {res.text}"
        data = res.json()
        assert data["status"] == "ok"
        assert data["model_version"] == "2.1.0"
        assert data["features_before_pca"] == 621
        assert data["qubits"] == 4
        assert data["patient_count"] == 24
        p(f"  -> v2.1.0 Health OK: version={data['model_version']}, qubits={data['qubits']}, features={data['features_before_pca']}")

        # Generate reproducible 621-dim dummy features
        rng = np.random.default_rng(42)
        sample_621 = rng.standard_normal(621).tolist()

        # Test 4: POST /api/v2.1.0/analyze-features with {"features": [...]}
        p("\n[Test 4] Testing POST /api/v2.1.0/analyze-features with object payload...")
        res = client.post("/api/v2.1.0/analyze-features", json={"features": sample_621})
        assert res.status_code == 200, f"Expected 200, got {res.status_code}: {res.text}"
        data = res.json()
        assert data["status"] == "ok"
        assert data["model_version"] == "2.1.0"
        assert data["prediction"] in (0, 1)
        assert data["label"] in ("seizure", "non_seizure")
        assert "non_seizure" in data["probabilities"]
        assert "seizure" in data["probabilities"]
        assert data["processing_time_ms"] > 0
        p(f"  -> Object payload OK: prediction={data['prediction']} ({data['label']}), probs={data['probabilities']}, time={data['processing_time_ms']}ms")

        # Test 5: POST /api/v2.1.0/analyze-features with bare list payload
        p("\n[Test 5] Testing POST /api/v2.1.0/analyze-features with bare list payload...")
        res = client.post("/api/v2.1.0/analyze-features", json=sample_621)
        assert res.status_code == 200, f"Expected 200, got {res.status_code}: {res.text}"
        data = res.json()
        assert data["status"] == "ok"
        assert data["model_version"] == "2.1.0"
        assert data["prediction"] in (0, 1)
        p(f"  -> Bare list payload OK: prediction={data['prediction']} ({data['label']})")

        # Test 6: POST /api/v2.1.0/analyze-features with batch of 2 samples
        p("\n[Test 6] Testing POST /api/v2.1.0/analyze-features with batch of 2 samples...")
        batch_samples = [sample_621, rng.standard_normal(621).tolist()]
        res = client.post("/api/v2.1.0/analyze-features", json={"features": batch_samples})
        assert res.status_code == 200, f"Expected 200, got {res.status_code}: {res.text}"
        data = res.json()
        assert data["status"] == "ok"
        assert data["sample_count"] == 2
        assert len(data["predictions"]) == 2
        p(f"  -> Batch payload OK: sample_count={data['sample_count']}, predictions={[p['prediction'] for p in data['predictions']]}")

        # Test 7: Reject invalid feature dimensions (20 features)
        p("\n[Test 7] Testing rejection of invalid dimensions (20 features)...")
        sample_20 = [0.5] * 20
        res = client.post("/api/v2.1.0/analyze-features", json={"features": sample_20})
        assert res.status_code == 400, f"Expected 400, got {res.status_code}: {res.text}"
        p(f"  -> Invalid dimensions rejected cleanly: {res.json()['detail']}")

        # Test 8: Reject NaN / infinity values
        p("\n[Test 8] Testing rejection of NaN values...")
        import json
        payload_nan = json.dumps({"features": [float("nan")] + [0.0] * 620})
        res = client.post("/api/v2.1.0/analyze-features", content=payload_nan, headers={"Content-Type": "application/json"})
        assert res.status_code == 400, f"Expected 400, got {res.status_code}: {res.text}"
        p(f"  -> NaN rejected cleanly: {res.json()['detail']}")

        # Test 9: Reject empty features
        p("\n[Test 9] Testing rejection of empty features...")
        res = client.post("/api/v2.1.0/analyze-features", json={"features": []})
        assert res.status_code == 400, f"Expected 400, got {res.status_code}: {res.text}"
        p(f"  -> Empty features rejected cleanly: {res.json()['detail']}")

        # Test 10: Verify v1.3.0 health endpoint remains functional and untouched
        p("\n[Test 10] Verifying v1.3.0 health endpoint /api/health...")
        res = client.get("/api/health")
        assert res.status_code == 200, f"Expected 200, got {res.status_code}: {res.text}"
        data = res.json()
        assert data["status"] == "ok"
        assert data["model_version"] == "v1_3_0"
        assert data["features_before_pca"] == 20
        assert data["qubits"] == 4
        p(f"  -> v1.3.0 Health preserved OK: version={data['model_version']}, features_before_pca={data['features_before_pca']}")

    p("\n=================================================================")
    p("ALL 10 INTEGRATION TESTS PASSED SUCCESSFULLY!")
    p("=================================================================")

if __name__ == "__main__":
    main()
