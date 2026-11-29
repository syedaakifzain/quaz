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
    get_seizure_intervals,
)

total_edf = 0
total_annotated = 0
total_seizure_recordings = 0
total_intervals = 0
missing_annotations = []
errors = []

for patient_dir in sorted(ROOT.glob("chb*")):
    if not patient_dir.is_dir():
        continue

    summary = discover_summary_file(patient_dir)

    if summary is None:
        errors.append(f"{patient_dir.name}: summary missing")
        continue

    try:
        annotations = parse_summary_file(summary)
    except Exception as exc:
        errors.append(f"{patient_dir.name}: {exc}")
        continue

    edf_files = sorted(patient_dir.glob("*.edf"))

    for edf in edf_files:
        total_edf += 1

        if edf.name not in annotations.file_annotations:
            missing_annotations.append(f"{patient_dir.name}/{edf.name}")
            continue

        total_annotated += 1
        intervals = get_seizure_intervals(annotations, edf.name)

        if intervals:
            total_seizure_recordings += 1
            total_intervals += len(intervals)

print("\n===== ANNOTATION PARSER VALIDATION =====")
print("EDF recordings:", total_edf)
print("EDF files matched to summary:", total_annotated)
print("EDF files missing from summary:", len(missing_annotations))
print("Recordings with seizures:", total_seizure_recordings)
print("Total seizure intervals:", total_intervals)
print("Parser errors:", len(errors))

if missing_annotations:
    print("\nMissing annotation entries (first 20):")
    for item in missing_annotations[:20]:
        print(" -", item)

if errors:
    print("\nErrors:")
    for item in errors:
        print(" -", item)

print("========================================")
