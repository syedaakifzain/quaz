"""
Quantum EEG Classifier v2.1.0 — Inference
Does not train or modify model artifacts.
"""

from pathlib import Path
import json

import joblib
import numpy as np

from qiskit.circuit.library import zz_feature_map, real_amplitudes
from qiskit_aer.primitives import SamplerV2


class QuantumEEGInferenceV210:

    def __init__(self, model_dir=None):
        root = Path(__file__).resolve().parents[2]
        self.model_dir = Path(model_dir) if model_dir else root / "models" / "v2_1_0"

        self.standard_scaler = joblib.load(
            self.model_dir / "standard_scaler.joblib"
        )
        self.pca = joblib.load(self.model_dir / "pca.joblib")
        self.angle_scaler = joblib.load(
            self.model_dir / "angle_scaler.joblib"
        )
        self.weights = np.load(
            self.model_dir / "quantum_weights.npy"
        )

        with open(self.model_dir / "metadata.json", encoding="utf-8") as f:
            self.metadata = json.load(f)

        if self.weights.shape != (8,):
            raise ValueError(f"Expected 8 quantum weights, got {self.weights.shape}")

        self.feature_map = zz_feature_map(
            feature_dimension=4,
            reps=1,
            entanglement="linear"
        )

        self.ansatz = real_amplitudes(
            num_qubits=4,
            reps=1,
            entanglement="linear"
        )

        self.sampler = SamplerV2(default_shots=256, seed=42)

        if self.feature_map.num_parameters != 4:
            raise ValueError("Feature map parameter count mismatch")

        if self.ansatz.num_parameters != 8:
            raise ValueError("Ansatz parameter count mismatch")

    def preprocess(self, X):
        X = np.asarray(X, dtype=np.float64)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.ndim != 2 or X.shape[1] != 621:
            raise ValueError(f"Expected (N, 621) features, got {X.shape}")

        if not np.isfinite(X).all():
            raise ValueError("Input contains NaN or infinity")

        X_scaled = self.standard_scaler.transform(X)
        X_reduced = self.pca.transform(X_scaled)
        X_angles = self.angle_scaler.transform(X_reduced)

        return X_angles

    def _build_circuit(self, angles):
        circuit = self.feature_map.compose(self.ansatz)

        bindings = {}

        bindings.update({
            parameter: float(value)
            for parameter, value in zip(
                self.feature_map.parameters, angles
            )
        })

        bindings.update({
            parameter: float(value)
            for parameter, value in zip(
                self.ansatz.parameters, self.weights
            )
        })

        circuit = circuit.assign_parameters(bindings)
        circuit.measure_all()

        return circuit

    def predict_proba(self, X):
        X_angles = self.preprocess(X)

        circuits = [
            self._build_circuit(row)
            for row in X_angles
        ]

        job = self.sampler.run(circuits)
        results = job.result()

        probabilities = []

        for result in results:
            counts = result.data.meas.get_counts()
            total = sum(counts.values())

            class_counts = [0, 0]

            for bitstring, count in counts.items():
                bits = bitstring.replace(" ", "")
                class_index = int(bits, 2) % 2
                class_counts[class_index] += count

            probabilities.append([
                class_counts[0] / total,
                class_counts[1] / total
            ])

        probabilities = np.asarray(probabilities, dtype=np.float64)

        if not np.isfinite(probabilities).all():
            raise RuntimeError("Quantum probabilities are not finite")

        return probabilities

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return np.argmax(probabilities, axis=1)

    def predict_one(self, X):
        probabilities = self.predict_proba(X)[0]
        prediction = int(np.argmax(probabilities))

        return {
            "prediction": prediction,
            "label": "seizure" if prediction == 1 else "non_seizure",
            "probabilities": {
                "non_seizure": float(probabilities[0]),
                "seizure": float(probabilities[1])
            }
        }
