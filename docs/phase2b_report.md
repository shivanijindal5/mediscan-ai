# MediScan AI — Phase 2b Verification & Calibration Report

**Branch:** `audit/phase-1`  
**Date:** 2026-11-27  
**Raw Metric Outputs:** `results/ood_calibration_nih_val.json`, `results/test_split_thresholds_comparison.json`, `results/nih_demo_samples_manifest.json`, `results/e2e_predict.json`.

---

## 1. Demo Samples Audit & Real NIH Test-Split Demos

### Audit of Existing `frontend/public/samples/` (and `tests/external_samples/chest_xray/`)
- Visual and pixel inspection of `sample_cardiomegaly.png`, `sample_effusion.png`, and `sample_nodule.png` (`400x400`, `min=20`, `max=201–240`, `std=53.1–63.9`) confirmed they are **synthetic geometric drawings** (blurred ellipses/rectangles/arcs), **not** real chest radiographs. This explains why the served ensemble produced low-confidence `Infiltration (~35%)` scores and `ResNetAE` MSE values (`6,602.8–7,891.3`) in the warning band.
- All three legacy synthetic files were kept in place and relabeled in `frontend/src/components/UploadZone.jsx` as **Legacy Synthetic Patterns**.

### Real Public-Domain NIH Test-Split Demo Samples Added
Four real chest radiographs from the held-out NIH ChestX-ray14 test split (`results/nih_demo_samples_manifest.json`) were added to `frontend/public/samples/` and `tests/external_samples/real_chest/`, and labeled explicitly as **Real NIH ChestX-ray14 Demos** in `UploadZone.jsx`:

| Demo File | NIH Image Index | Ground-Truth Label | Served Ensemble Top Impression & Probabilities (`POST /api/predict`) | AE MSE |
| :--- | :--- | :--- | :--- | ---: |
| `nih_cardiomegaly.png` | `00000272_000.png` | `Cardiomegaly` | `No findings (all probabilities weak / low confidence)` — Highest: `Cardiomegaly (39.9%)` (just below `0.42` tuned threshold) | 5,671.1 |
| `nih_effusion.png` | `00000025_000.png` | `Effusion` | `Effusion (59.1%)` (`has_findings = true`, `threshold_used = 0.39`) | 4,063.8 |
| `nih_pneumothorax.png` | `00000090_009.png` | `Pneumothorax` | `No findings (all probabilities weak / low confidence)` — Highest: `Effusion (37.7%)` | 4,261.8 |
| `nih_normal.png` | `00000014_000.png` | `No Finding` | `No findings (all probabilities weak / low confidence)` — Highest: `Fibrosis (32.8%)` | 3,065.8 |

---

## 2. Threshold Comparison on the Held-Out TEST Split

Evaluated fixed `0.50` vs `models/thresholds.json` (which was tuned on the **tuning set**: 14,128 NIH validation samples, achieving tuning-set Macro F1 = `0.2699`, Micro F1 = `0.3281`) on all **14,118 held-out NIH test samples** (`results/test_split_thresholds_comparison.json`):

- **Test-Split Aggregate:**
  - **Fixed `0.50`:** Macro F1 = **0.1362** | Micro F1 = **0.2402**
  - **`models/thresholds.json`:** Macro F1 = **0.2682** | Micro F1 = **0.3379**

| Disease Finding | Test Pos | Tuned Cutoff | Fixed 0.50 P | Fixed 0.50 R | Fixed 0.50 F1 | Tuned P | Tuned R | Tuned F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Atelectasis | 1,533 | 0.38 | 0.5556 | 0.0946 | 0.1616 | 0.2581 | 0.5943 | 0.3599 |
| Cardiomegaly | 381 | 0.42 | 0.4538 | 0.1549 | 0.2309 | 0.3206 | 0.2651 | 0.2902 |
| Effusion | 1,770 | 0.39 | 0.5125 | 0.4520 | 0.4803 | 0.3727 | 0.7277 | 0.4929 |
| Infiltration | 2,428 | 0.40 | 0.3843 | 0.1750 | 0.2405 | 0.2954 | 0.5276 | 0.3787 |
| Mass | 810 | 0.41 | 0.4888 | 0.1617 | 0.2430 | 0.3197 | 0.3568 | 0.3372 |
| Nodule | 841 | 0.38 | 0.4741 | 0.0761 | 0.1311 | 0.2435 | 0.3008 | 0.2691 |
| Pneumonia | 162 | 0.38 | 0.0000 | 0.0000 | 0.0000 | 0.0608 | 0.1358 | 0.0840 |
| Pneumothorax | 506 | 0.35 | 0.1000 | 0.0020 | 0.0039 | 0.1464 | 0.2905 | 0.1947 |
| Consolidation | 653 | 0.36 | 0.3333 | 0.0015 | 0.0030 | 0.1608 | 0.4196 | 0.2325 |
| Edema | 353 | 0.36 | 0.1111 | 0.0028 | 0.0055 | 0.1801 | 0.3598 | 0.2401 |
| Emphysema | 285 | 0.39 | 0.7170 | 0.1333 | 0.2249 | 0.2981 | 0.2175 | 0.2515 |
| Fibrosis | 204 | 0.38 | 0.2963 | 0.0392 | 0.0693 | 0.1077 | 0.2255 | 0.1458 |
| Pleural_Thickening | 446 | 0.37 | 0.3077 | 0.0090 | 0.0174 | 0.1576 | 0.2466 | 0.1923 |
| Hernia | 19 | 0.39 | 0.5000 | 0.0526 | 0.0952 | 0.4444 | 0.2105 | 0.2857 |

*Note:* Both the tuning set (validation split) and held-out test split are NIH ChestX-ray14 data.

---

## 3. Data-Driven OOD Calibration (500 Random NIH Validation Images)

Computed `ResNetAE(weights="101-elastic")` reconstruction error and input-quality statistics across **500 random NIH validation images** (`random_state=42`, `results/ood_calibration_nih_val.json`):

| Metric | Min | Median | p95 | p99 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `ae_mse` | 909.16 | 3,267.09 | **6,491.98** | **8,525.68** | 10,052.83 |
| `ae_mae` | 19.30 | 39.65 | 54.09 | 57.64 | 65.28 |
| `rgb_channel_diff` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `intensity_mean` | 60.06 | 125.12 | 169.89 | 180.27 | 184.59 |
| `intensity_std` | 29.67 | 59.23 | 72.05 | 76.75 | 86.65 |
| `aspect_ratio` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| `min_dim` | 224.00 | 224.00 | 224.00 | 224.00 | 224.00 |

- **Cutoffs set from validation percentiles (not tuned on external folders):**
  - `AE_MSE_WARN = 6492.0` (**p95** of NIH validation `ae_mse`)
  - `AE_MSE_REJECT = 8526.0` (**p99** of NIH validation `ae_mse`)
  - `MIN_INTENSITY_STD = 15.0` (safely below NIH validation `min = 29.67`)

---

## 4. External Evaluation & HTTP End-to-End `/api/predict` (`results/e2e_predict.json`)

> **Folder note:** On disk, `tests/external_samples/` initially contained only `chest_xray/` and `non_chest/` from Phase 2. For Phase 2b, `real_chest/` was populated with the 4 real NIH test-split images, `non_medical/` with the 5 non-medical/invalid images, and `other_radiographs/` with 2 synthetic monochrome proxy images (`proxy_bone_xray.png` and `proxy_axial_ct.png`) because no external hand/knee/CT files were present on disk.

Started `uvicorn backend.main:app` on `127.0.0.1:8000` and called `POST /api/predict` over HTTP for every file (`results/e2e_predict.json`):

| Folder | Total | Accepted | Rejected | Acceptance Rate | Rejection Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `real_chest` (4 NIH test CXRs) | 4 | 4 | 0 | **100.0%** | 0.0% |
| `other_radiographs` (2 monochrome proxies) | 2 | 2 | 0 | **100.0%** | 0.0% |
| `non_medical` (5 non-medical/invalid) | 5 | 0 | 5 | 0.0% | **100.0%** |
| `chest_xray` (3 legacy synthetic patterns) | 3 | 3 (`warning`) | 0 | **100.0%** | 0.0% |

**Plain Limitation Statement (added to `README.md`, `UploadZone.jsx`, and `ResultsView.jsx`):**
Both `proxy_bone_xray.png` (`ae_mse = 1593.4`) and `proxy_axial_ct.png` (`ae_mse = 3547.3`) were **accepted** (`status = "ok"`). The input-quality gate **cannot** reliably detect or reject other-body-part X-rays (hand, knee) or CT slices.

---

## 5. Test Suite Execution Results

All four test suites ran after the final Phase 2b edits and passed:

- `python test_phase1_audit.py`: **PASSED** (`Ran 4 tests in 2.210s — OK`)
- `python test_phase2_serving.py`: **PASSED** (`Ran 3 tests — OK`)
- `python test_full_system.py`: **PASSED** (`ALL VERIFICATION CHECKS PASSED (100% OPERATIONAL)`)
- `python test_ml_pipeline.py`: **PASSED** (`ALL ML PHASES (1-6) PASSED AND VERIFIED`)
