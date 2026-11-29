import sys
from pathlib import Path

ROOT = Path(
    "data/raw/chbmit_official/extracted/"
    "chb-mit-scalp-eeg-database-1.0.0"
)

sys.path.insert(0, str(Path.cwd()))

from eeg_processing.annotations import (
    parse_summary_file,
    discover_summary_file,
)

def read_manifest(name):
    path = ROOT / name
    return {
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }

records = read_manifest("RECORDS")
seizure_records = read_manifest("RECORDS-WITH-SEIZURES")

actual_edfs = set()
summary_seizures = set()
sidecar_seizures = set()
missing_summaries = []
errors = []

for patient in sorted(ROOT.glob("chb*")):
    if not patient.is_dir():
        continue

    for edf in patient.glob("*.edf"):
        actual_edfs.add(f"{patient.name}/{edf.name}")

    for sidecar in patient.glob("*.edf.seizures"):
        sidecar_seizures.add(
            f"{patient.name}/{sidecar.name.removesuffix('.seizures')}"
        )

    summary = discover_summary_file(patient)

    if summary is None:
        missing_summaries.append(patient.name)
        continue

    try:
        parsed = parse_summary_file(summary)

        for name, annotation in parsed.file_annotations.items():
            if annotation.seizure_intervals:
                summary_seizures.add(f"{patient.name}/{name}")

    except Exception as exc:
        errors.append(f"{patient.name}: {exc}")

print("\n===== GLOBAL CHB-MIT RECONCILIATION =====")
print("Actual EDF files:", len(actual_edfs))
print("RECORDS entries:", len(records))
print("RECORDS-WITH-SEIZURES entries:", len(seizure_records))
print("Summary seizure recordings:", len(summary_seizures))
print("Sidecar seizure recordings:", len(sidecar_seizures))

print("\n--- MANIFEST CONSISTENCY ---")
print("EDF missing from RECORDS:", len(actual_edfs - records))
print("RECORDS missing from EDF:", len(records - actual_edfs))
print("Seizure manifest entries missing from EDF:",
      len(seizure_records - actual_edfs))

print("\n--- SEIZURE ANNOTATION CONSISTENCY ---")
print("Manifest vs summary differences:",
      len(seizure_records ^ summary_seizures))
print("Manifest vs sidecar differences:",
      len(seizure_records ^ sidecar_seizures))

print("\n--- ERRORS ---")
print("Missing patient summaries:", missing_summaries)
print("Parser errors:", errors)

print("\n--- DIFFERENCES: MANIFEST VS SUMMARY ---")
for item in sorted(seizure_records ^ summary_seizures):
    print(item)

print("\n--- DIFFERENCES: MANIFEST VS SIDECARS ---")
for item in sorted(seizure_records ^ sidecar_seizures):
    print(item)

print("========================================")
