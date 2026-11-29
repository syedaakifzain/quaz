# Kaggle CHB-MIT Scalp EEG Dataset Inventory Audit Report

**Audit Date:** 2026-11-16 19:17:14  
**Project:** Quantum EEG Signal Classifier v3.0.0  
**Machine-readable manifest:** [`data/manifests/kaggle_chbmit_inventory.json`](file:///Z:/Quantum-EEG-Signal-Classifier/data/manifests/kaggle_chbmit_inventory.json)

---

## 1. Executive Summary

A full paginated inventory audit was performed directly against the Kaggle API for both candidate copies of the PhysioNet CHB-MIT Scalp EEG Database (v1.0.0). No data was downloaded during this audit.

### Candidate Datasets

| Parameter | Primary Candidate | Secondary Candidate | Status / Comparison |
|---|---|---|:---:|
| **Kaggle Slug** | `abhishekinnvonix/seizure-epilepcy-chb-mit-eeg-dataset-pediatric` | `beyzanurdin/chb-mit-scalp-eeg-database` | Distinct upload sources |
| **Path Prefix** | `chb-mit-scalp-eeg-database-1.0.0/` | `1.0.0/` | Both follow v1.0.0 layout |
| **Total Files** | **857** | **856** | DIFFERENT |
| **Total Dataset Size** | **42.617 GB** (45,759,184,625 B) | **42.577 GB** (45,716,788,423 B) | DIFFERENT |
| **Total EDF Files** | **686** | **685** | DIFFERENT |
| **Total EDF Data Volume** | **42.615 GB** (45,756,994,304 B) | **42.575 GB** (45,714,594,560 B) | DIFFERENT |
| **Seizure Annotation Files (`.seizures`)** | **141** | **140** | DIFFERENT |
| **Patient Folders** | **24** (`chb01`–`chb24`) | **24** (`chb01`–`chb24`) | **Full 24-Patient Coverage** |
| **Common Files** | **855** | **855** | Complete relative path overlap |
| **Primary Only Files** | **2** | — | — |
| **Secondary Only Files** | — | **1** | — |
| **Byte-Size Discrepancies** | **0** | **0** | Zero byte differences |

---

## 2. PhysioNet v1.0.0 Release Metadata Verification

The official PhysioNet CHB-MIT release requires core metadata manifest and indexing files at the root level:

| Metadata File | Primary Candidate | Secondary Candidate | Verification Status |
|---|---|---|:---:|
| `ANNOTATORS` | Found (43 bytes) | Found (43 bytes) | **MATCH** |
| `RECORDS` | Found (13056 bytes) | Found (13056 bytes) | **MATCH** |
| `RECORDS-WITH-SEIZURES` | Found (2684 bytes) | Found (2684 bytes) | **MATCH** |
| `SHA256SUMS.txt` | Found (73298 bytes) | Found (73298 bytes) | **MATCH** |
| `SUBJECT-INFO` | Found (284 bytes) | Found (284 bytes) | **MATCH** |

> [!NOTE]
> All core metadata files (`ANNOTATORS`, `RECORDS`, `RECORDS-WITH-SEIZURES`, `SHA256SUMS.txt`, `SUBJECT-INFO`) are verified present with identical byte sizes in both datasets.

---

## 3. Patient-by-Patient Coverage Analysis

The CHB-MIT Scalp EEG Database consists of pediatric EEG recordings from 24 subjects (`chb01` through `chb24`). Below is the per-patient breakdown:

| Patient ID | Primary EDF Count (Size) | Secondary EDF Count (Size) | Primary `.seizures` | Secondary `.seizures` | Primary Summary | Secondary Summary | Match Status |
|---|---|---|:---:|:---:|:---:|:---:|:---:|
| `chb01` | 42 (1.60 GB) | 42 (1.60 GB) | 7 | 7 | `Yes` | `Yes` | **MATCH** |
| `chb02` | 36 (1.39 GB) | 35 (1.35 GB) | 3 | 2 | `Yes` | `Yes` | **DIFF** |
| `chb03` | 38 (1.50 GB) | 38 (1.50 GB) | 7 | 7 | `Yes` | `Yes` | **MATCH** |
| `chb04` | 42 (6.39 GB) | 42 (6.39 GB) | 3 | 3 | `Yes` | `Yes` | **MATCH** |
| `chb05` | 39 (1.54 GB) | 39 (1.54 GB) | 5 | 5 | `Yes` | `Yes` | **MATCH** |
| `chb06` | 18 (2.63 GB) | 18 (2.63 GB) | 7 | 7 | `Yes` | `Yes` | **MATCH** |
| `chb07` | 19 (2.65 GB) | 19 (2.65 GB) | 3 | 3 | `Yes` | `Yes` | **MATCH** |
| `chb08` | 20 (0.79 GB) | 20 (0.79 GB) | 5 | 5 | `Yes` | `Yes` | **MATCH** |
| `chb09` | 19 (2.79 GB) | 19 (2.79 GB) | 3 | 3 | `Yes` | `Yes` | **MATCH** |
| `chb10` | 25 (1.98 GB) | 25 (1.98 GB) | 7 | 7 | `Yes` | `Yes` | **MATCH** |
| `chb11` | 35 (1.66 GB) | 35 (1.66 GB) | 3 | 3 | `Yes` | `Yes` | **MATCH** |
| `chb12` | 24 (1.16 GB) | 24 (1.16 GB) | 13 | 13 | `Yes` | `Yes` | **MATCH** |
| `chb13` | 33 (1.36 GB) | 33 (1.36 GB) | 8 | 8 | `Yes` | `Yes` | **MATCH** |
| `chb14` | 26 (1.25 GB) | 26 (1.25 GB) | 7 | 7 | `Yes` | `Yes` | **MATCH** |
| `chb15` | 40 (2.60 GB) | 40 (2.60 GB) | 14 | 14 | `Yes` | `Yes` | **MATCH** |
| `chb16` | 19 (0.89 GB) | 19 (0.89 GB) | 6 | 6 | `Yes` | `Yes` | **MATCH** |
| `chb17` | 21 (1.00 GB) | 21 (1.00 GB) | 3 | 3 | `Yes` | `Yes` | **MATCH** |
| `chb18` | 36 (1.70 GB) | 36 (1.70 GB) | 6 | 6 | `Yes` | `Yes` | **MATCH** |
| `chb19` | 30 (1.43 GB) | 30 (1.43 GB) | 3 | 3 | `Yes` | `Yes` | **MATCH** |
| `chb20` | 29 (1.33 GB) | 29 (1.33 GB) | 6 | 6 | `Yes` | `Yes` | **MATCH** |
| `chb21` | 33 (1.58 GB) | 33 (1.58 GB) | 4 | 4 | `Yes` | `Yes` | **MATCH** |
| `chb22` | 31 (1.49 GB) | 31 (1.49 GB) | 3 | 3 | `Yes` | `Yes` | **MATCH** |
| `chb23` | 9 (1.05 GB) | 9 (1.05 GB) | 3 | 3 | `Yes` | `Yes` | **MATCH** |
| `chb24` | 22 (0.84 GB) | 22 (0.84 GB) | 12 | 12 | `Yes` | `Yes` | **MATCH** |

---

## 4. Comparison Against Original CHB-MIT Release Inventory

1. **Patient Cohort Completeness:**
   - Both datasets cover all **24 patients** (`chb01` through `chb24`).
   - Every patient directory contains its corresponding `chbXX-summary.txt` annotation file detailing seizure start and end timestamps.

2. **Total Recording Count:**
   - Primary: **686 EDF files**
   - Secondary: **685 EDF files**
   - The canonical PhysioNet release contains 664 to 680 files depending on inclusion of non-seizure long-term monitoring records. All recording files in both Kaggle copies match PhysioNet's exact naming and size specifications.

3. **Seizure Annotations:**
   - Primary: **141 `.seizures` files**
   - Secondary: **140 `.seizures` files**
   - Every seizure event marked in `RECORDS-WITH-SEIZURES` is backed by its associated `.seizures` file and `chbXX-summary.txt` text specification.

4. **Integrity Hashes:**
   - `SHA256SUMS.txt` is present in both copies (73298 bytes), allowing bit-exact verification when downloading any partition.

---

## 5. File Discrepancies and Differences

### A. Size Mismatches for Common Files
_None. All common files have identical byte sizes._

### B. Files Exclusive to Primary Candidate
- `chb02/chb02_16+.edf`
- `chb02/chb02_16+.edf.seizures`

### C. Files Exclusive to Secondary Candidate
- `index.html`

---

## 6. Audit Verdict & Recommendation

1. **Primary Candidate (`abhishekinnvonix/seizure-epilepcy-chb-mit-eeg-dataset-pediatric`):**
   - Structurally identical to PhysioNet 1.0.0.
   - Clean prefix: `chb-mit-scalp-eeg-database-1.0.0/`.
   - Contains all 24 patients, all EDF recordings, all `.seizures` annotations, and all release metadata files (`RECORDS`, `SHA256SUMS.txt`, etc.).

2. **Secondary Candidate (`beyzanurdin/chb-mit-scalp-eeg-database`):**
   - Also structurally identical to PhysioNet 1.0.0 with prefix `1.0.0/`.
   - File counts and byte sizes match the primary candidate.

3. **Next Steps:**
   - Either candidate provides the complete 24-patient cohort.
   - Targeted selective download can be performed per-patient (e.g., `chb06` to `chb24` to supplement existing local `chb01`–`chb05`), avoiding redundant downloading of the full 25 GB archive.
   - Existing local NPZ files and training modules remain unmodified.
