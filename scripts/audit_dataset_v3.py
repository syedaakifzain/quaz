import json
import os
from pathlib import Path
from datetime import datetime

ROOT = Path("data/raw/chbmit_official/extracted")

# Locate the existing feature dataset.
candidates = [
    Path("features_23ch_621"),
    Path("data/features_23ch_621"),
]

NPZ_ROOT = next((p for p in candidates if p.exists()), candidates[0])

CHECKPOINT = Path("checkpoints/v3_0_0/dataset/audit.json")
REPORT = Path("reports/v3_0_0/dataset_audit.json")

CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
REPORT.parent.mkdir(parents=True, exist_ok=True)

if not ROOT.exists():
    raise FileNotFoundError(f"EDF directory not found: {ROOT}")

edf_files = sorted(ROOT.rglob("*.edf"))
annotation_files = sorted(ROOT.rglob("*.edf.seizures"))

existing_npz = (
    sorted(NPZ_ROOT.rglob("*.npz"))
    if NPZ_ROOT.exists() else []
)

patients = sorted({
    f.parent.name.lower()
    for f in edf_files
})

state = {
    "timestamp": datetime.now().isoformat(),
    "edf_count": len(edf_files),
    "annotation_count": len(annotation_files),
    "npz_count": len(existing_npz),
    "patients": patients,
    "edf_files": [str(f) for f in edf_files],
    "npz_files": [str(f) for f in existing_npz],
    "status": "inventory_scanned"
}

def atomic_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(temp, path)

atomic_json(CHECKPOINT, state)
atomic_json(REPORT, state)

print("\n===== DATASET AUDIT =====")
print("EDF recordings:", len(edf_files))
print("Seizure annotations:", len(annotation_files))
print("NPZ recordings:", len(existing_npz))
print("Patients:", len(patients))
print("Feature directory:", NPZ_ROOT)
print("Checkpoint:", CHECKPOINT)
print("Report:", REPORT)
print("=========================")
