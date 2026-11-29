import sys
from pathlib import Path

ROOT = Path(
    "data/raw/chbmit_official/extracted/"
    "chb-mit-scalp-eeg-database-1.0.0/chb24"
)

sys.path.insert(0, str(Path.cwd()))

from eeg_processing.annotations import (
    parse_summary_file,
    discover_summary_file,
)

summary = discover_summary_file(ROOT)

print("\n===== CHB24 ANNOTATION INVESTIGATION =====")
print("Summary file:", summary)

annotations = parse_summary_file(summary)

edf_names = {p.name for p in ROOT.glob("*.edf")}
summary_names = set(annotations.file_annotations.keys())
sidecar_names = {
    p.name.removesuffix(".seizures")
    for p in ROOT.glob("*.edf.seizures")
}

print("\nEDF recordings:", len(edf_names))
print("Summary entries:", len(summary_names))
print("Seizure sidecars:", len(sidecar_names))

print("\n--- EDF FILES MISSING FROM SUMMARY ---")
for name in sorted(edf_names - summary_names):
    print(name, "| Sidecar:", name in sidecar_names)

print("\n--- SUMMARY ENTRIES WITHOUT EDF ---")
for name in sorted(summary_names - edf_names):
    print(name)

print("\n--- SUMMARY SEIZURE RECORDINGS ---")
for name, annotation in sorted(annotations.file_annotations.items()):
    if annotation.seizure_intervals:
        print(name, "| Intervals:", len(annotation.seizure_intervals))

print("========================================")
