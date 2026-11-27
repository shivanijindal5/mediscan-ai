# MediScan AI — Phase 2 Serving Fixes Report

**Branch:** `audit/phase-1`  
**Date:** 2026-11-25  
**Raw Metric Outputs:** `results/threshold_tuning.json`, `results/external_samples_before.json`, `results/external_samples_after.json`, `models/thresholds.json`.

---

## 1. Summary of Phase 2 Changes

1. **Input-Quality & Out-of-Distribution (OOD) Guard (`backend/service.py`):**
   - Added `assess_input_quality()` before running pathology inference:
     - **Heuristics:** Minimum dimension (`>= 128px`), aspect ratio (`<= 2.5`), grayscale consistency (`mean RGB channel diff <= 10.0`), contrast (`intensity std >= 12.0`), and exposure warnings (`mean < 12.0` or `> 243.0`).
     - **Autoencoder OOD:** Uses TorchXRayVision `ResNetAE(weights="101-elastic")` reconstruction MSE on `dense_tensor` (`[-1024, 1024]`). `MSE > 18000` rejects the input; `12000 < MSE <= 18000` raises a warning.
     - Rejected inputs return `input_quality.accepted = false`, `has_findings = false`, `predictions = []`, `gradcam_image = null`, and a clear user-facing reason list.
2. **Low-Confidence Rule (`backend/service.py`):**
   - When no pathology meets its threshold and the highest score is `< 0.40`, `low_confidence = true` is set, the impression states `"No findings (all probabilities weak / low confidence)"`, and a warning is added to `warnings`.
3. **Per-Class Validation Thresholds (`ml/tune_thresholds.py`, `models/thresholds.json`):**
   - Because `ModelEnsemble` outputs already have `op_norm` applied internally by TorchXRayVision, `op_threshs` were **not** re-applied.
   - Tuned per-class F1-maximizing thresholds on the **14,128** NIH validation samples (`results/threshold_tuning.json`):
     - **Baseline (`0.50` fixed):** Macro F1 = **0.1293** | Micro F1 = **0.2047**
     - **Tuned (`models/thresholds.json`):** Macro F1 = **0.2699** | Micro F1 = **0.3281**
     - Per-class thresholds range from `0.35` (Pneumothorax) to `0.42` (Cardiomegaly).
     - *Note:* The validation split is also NIH ChestX-ray14 data (the same dataset family used to train `densenet121-res224-nih`), not an external hospital cohort.
   - The backend uses `models/thresholds.json` by default (`threshold_type: "validation_f1_tuned_per_class"`) and treats the UI slider (`?threshold=...`) as an explicit override (`threshold_type: "user_slider_override"`).
4. **Ensemble Missing-Pathology Handling (`ml/ensemble.py`):**
   - Removed silent copying of DenseNet's probability into ResNet's slot when a pathology is missing from ResNet. Missing entries are recorded in `last_missing_notes` (surfaced in `model_info.missing_pathology_notes`) and excluded from the weighted average denominator.
5. **Honest Metadata & Documentation (`backend/service.py`, `README.md`, `frontend/`):**
   - Removed `"clinical_calibrated_cutoff"`.
   - Added `model_info` describing the exact served TorchXRayVision weights (`densenet121-res224-nih`, `resnet50-res512-all`), training datasets, and `local_checkpoint_used: false`.
   - Updated `ResultsView.jsx` and `App.jsx` to display `input_quality` rejections/warnings, `low_confidence` notices, `model_info`, and `threshold_type`, and updated `README.md` to clearly distinguish pretrained weights from original work.
6. **Tests (`test_full_system.py`, `test_phase2_serving.py`):**
   - Fixed `test_full_system.py` for `/api/health` (`ensemble_ready` instead of `model_loaded`).
   - Added `test_phase2_serving.py` covering `tests/external_samples/`, `aggregate_outputs` missing-pathology reporting, and `model_info`.

---

## 2. Before / After Predictions on `tests/external_samples/`

| Group | Sample File | Before (Phase 1) | After (Phase 2) | AE MSE |
| :--- | :--- | :--- | :--- | ---: |
| `chest_xray` | `sample_cardiomegaly.png` | No findings above threshold (`Infiltration 35.5%`) | Accepted (`quality=ok`); Low confidence (`35.5%`, `validation_f1_tuned_per_class`) | 6,602.8 |
| `chest_xray` | `sample_effusion.png` | No findings above threshold (`Infiltration 35.1%`) | Accepted (`quality=ok`); Low confidence (`35.1%`, `validation_f1_tuned_per_class`) | 6,655.3 |
| `chest_xray` | `sample_nodule.png` | No findings above threshold (`Infiltration 35.3%`) | Accepted (`quality=ok`); Low confidence (`35.3%`, `validation_f1_tuned_per_class`) | 7,891.3 |
| `non_chest` | `all_black.png` | No findings (`Infiltration 47.5%`) | **Rejected** (`intensity std 0.0 < 12.0`, `predictions=[]`) | 287.0 |
| `non_chest` | `color_landscape.jpg` | No findings (`Infiltration 32.7%`) | **Rejected** (`not grayscale, diff 97.9 > 10.0`, `predictions=[]`) | 8,355.9 |
| `non_chest` | `hero_graphic.png` | **Infiltration (57.6%, `has_findings=True`)** | **Rejected** (`AE MSE 28884.4 > 18000`, `predictions=[]`) | 28,884.4 |
| `non_chest` | `random_noise.png` | No findings (`Pleural Thickening 39.6%`) | **Rejected** (`not grayscale` + `AE MSE 117677 > 18000`, `predictions=[]`) | 117,677.0 |
| `non_chest` | `tiny_icon.png` | No findings (`Infiltration 40.4%`) | **Rejected** (`32x32 < 128px` + `std 0.0 < 12.0`, `predictions=[]`) | 13,799.1 |

---

## 3. What Still Cannot Be Detected (Known Limitations)

- **Other-body-part X-rays (e.g., hand, knee, spine, pelvis) and CT/MRI slices:** Simple heuristics (grayscale, resolution, aspect ratio, contrast) cannot distinguish a chest X-ray from another monochrome radiograph or CT slice. While `ResNetAE` (`101-elastic`) may flag some of them if reconstruction error exceeds `18,000`, it is not trained as a body-part classifier and cannot reliably reject all non-chest radiographs.
- **Grayscale natural photos with chest-like contrast/MSE:** A monochrome natural image whose `ResNetAE` MSE falls below `18,000` would pass the gate with at most a warning (`12,000 < MSE <= 18,000`).
- **Inverted/flipped or rotated radiographs & external hospital domain shift:** Orientation errors and out-of-domain scanner calibrations are not explicitly detected, and `models/thresholds.json` was tuned on NIH data rather than an external clinical cohort.
