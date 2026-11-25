# MediScan AI — Phase 1 Audit Report

**Branch:** `audit/phase-1`  
**Date:** 2026-11-25  
**Scope:** Audit & safe fixes only (no retraining, no changes to served inference behavior).  
**Raw Metric Outputs:** Saved under `results/` (`missing_files_audit.json`, `op_threshs_audit.json`, `eval_old_checkpoint.json`, `eval_served_ensemble.json`).

---

## 1. Dataset & Missing-File Audit

**CSV:** `C:\Users\shiva\Documents\MediScan-AI\data\nih-chest-x-ray-14-224x224-resized\Data_Entry_2017.csv`  
**Image Directory:** `C:\Users\shiva\Documents\MediScan-AI\data\nih-chest-x-ray-14-224x224-resized\images-224\images-224`

- **Official NIH split files (`train_val_list.txt` / `test_list.txt`):** Not present in the data folder. `split_by_patient(..., data_dir=...)` now supports them automatically if they are added later.
- **Missing files overall and per split (before filtering):**

| Scope | Total CSV Rows | Present on Disk | Missing on Disk | Missing % |
| :--- | ---: | ---: | ---: | ---: |
| **Overall** | 112,120 | 94,392 | 17,728 | 15.81% |
| Unfiltered Train (70% patients) | 78,708 | 66,489 | 12,219 | 15.52% |
| Unfiltered Val (15% patients) | 16,757 | 14,182 | 2,575 | 15.37% |
| Unfiltered Test (15% patients) | 16,655 | 13,721 | 2,934 | 17.62% |

### Phase 1 Fixes Applied
1. Added `filter_existing(df, img_dir)` in `ml/dataset.py` and called it **before** `split_by_patient()` in `ml/train.py`, `ml/evaluate.py`, and `ml/evaluate_app.py`.
   - **Filtered split counts (seed=42, 70/15/15):** Train = 66,146 rows (16,919 patients), Val = 14,128 rows (3,625 patients), Test = 14,118 rows (3,626 patients).
2. Removed the silent all-black image fallback in `ChestXrayDataset.__getitem__`; missing or unreadable images now raise `FileNotFoundError` / `RuntimeError`.
3. Consolidated split ratios (`DEFAULT_TRAIN_RATIO = 0.70`, `DEFAULT_VAL_RATIO = 0.15`, `DEFAULT_TEST_RATIO = 0.15`, `DEFAULT_SPLIT_SEED = 42`) in `ml/dataset.py` with assertions that train/val/test patient sets are strictly disjoint.
4. Fixed `test_ml_pipeline.py` so its 1-epoch sanity test writes to `test_run_data/models` instead of overwriting `models/mediscan_densenet121.pth`.

---

## 2. Checkpoint Audit (`models/mediscan_densenet121.pth`)

### Verified Metadata
- `epoch`: `1`
- `val_loss`: `0.7041` (`~ln(2) = 0.6931`)
- `architecture`: `DenseNet-121`
- `classes` (alphabetical): `['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Effusion', 'Emphysema', 'Fibrosis', 'Hernia', 'Infiltration', 'Mass', 'Nodule', 'Pleural_Thickening', 'Pneumonia', 'Pneumothorax']`
- `ml/dataset.py` `DISEASE_CLASSES` (NIH order): `['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 'Fibrosis', 'Pleural_Thickening', 'Hernia']`

### Phase 1 Fixes Applied
- Updated `load_checkpoint_strictly` in `ml/model.py` to use `strict=True` (no silent `strict=False`) and validate `checkpoint["classes"]`, failing loudly on key or class-order mismatches unless `allow_class_reorder=True` is explicitly passed with `build_class_index_map()`.
- Updated `ml/evaluate.py` to remap checkpoint output columns via `checkpoint["classes"]` and report ROC-AUC, AP, Precision, Recall, F1, and positive counts.

### Re-Evaluation of `models/mediscan_densenet121.pth` (14,118 Filtered Test Samples)
Raw output saved to `results/eval_old_checkpoint.json`.

| Disease Finding | Positives | ROC-AUC | AP | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Atelectasis | 1,533 | 0.5215 | 0.1165 | 0.1215 | 0.0587 | 0.0792 |
| Cardiomegaly | 381 | 0.5094 | 0.0295 | 0.0299 | 0.0394 | 0.0340 |
| Effusion | 1,770 | 0.4673 | 0.1165 | 0.1074 | 0.0271 | 0.0433 |
| Infiltration | 2,428 | 0.5120 | 0.1807 | 0.0000 | 0.0000 | 0.0000 |
| Mass | 810 | 0.4599 | 0.0511 | 0.0534 | 0.6012 | 0.0980 |
| Nodule | 841 | 0.4997 | 0.0584 | 0.0603 | 0.3757 | 0.1039 |
| Pneumonia | 162 | 0.4795 | 0.0126 | 0.0105 | 0.6728 | 0.0207 |
| Pneumothorax | 506 | 0.4883 | 0.0364 | 0.0606 | 0.0040 | 0.0074 |
| Consolidation | 653 | 0.5815 | 0.0611 | 0.0826 | 0.0138 | 0.0236 |
| Edema | 353 | 0.5753 | 0.0298 | 0.0234 | 0.0623 | 0.0341 |
| Emphysema | 285 | 0.5712 | 0.0247 | 0.0265 | 0.1018 | 0.0420 |
| Fibrosis | 204 | 0.5111 | 0.0147 | 0.0000 | 0.0000 | 0.0000 |
| Pleural_Thickening | 446 | 0.4861 | 0.0316 | 0.0325 | 0.1906 | 0.0555 |
| Hernia | 19 | 0.4385 | 0.0012 | 0.0000 | 0.0000 | 0.0000 |
| **Mean / Aggregate** | — | **0.5072** | **0.0546** | — | — | **0.0387** (Macro) / **0.0581** (Micro) |

**Conclusion:** Confirmed — even after fixing the label-order bug and dropping missing files, the checkpoint achieves near-random **0.5072** mean ROC-AUC. It is simply an undertrained 1-epoch model (`val_loss = 0.7041`), and `backend/service.py` does not load it.

---

## 3. Served Model Evaluation (`ml/evaluate_app.py`)

> **IMPORTANT NOTICE:** The served TorchXRayVision models (`densenet121-res224-nih` and `resnet50-res512-all`) were trained on NIH ChestX-ray14 data. Therefore, evaluating them on the NIH held-out test split is **not** a true unseen-data test.

Evaluated `ModelEnsemble` (60% `densenet121-res224-nih` + 40% `resnet50-res512-all`) through `ensemble.prepare_tensors()` on all **14,118** filtered test images (`results/eval_served_ensemble.json`, threshold = 0.50):

| Disease Finding | Positives | ROC-AUC | AP | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Atelectasis | 1,533 | 0.7728 | 0.3126 | 0.5556 | 0.0946 | 0.1616 |
| Cardiomegaly | 381 | 0.8570 | 0.2325 | 0.4538 | 0.1549 | 0.2309 |
| Effusion | 1,770 | 0.8528 | 0.4888 | 0.5125 | 0.4520 | 0.4803 |
| Infiltration | 2,428 | 0.6878 | 0.3038 | 0.3843 | 0.1750 | 0.2405 |
| Mass | 810 | 0.8015 | 0.2874 | 0.4888 | 0.1617 | 0.2430 |
| Nodule | 841 | 0.7062 | 0.2031 | 0.4741 | 0.0761 | 0.1311 |
| Pneumonia | 162 | 0.7526 | 0.0361 | 0.0000 | 0.0000 | 0.0000 |
| Pneumothorax | 506 | 0.7524 | 0.1138 | 0.1000 | 0.0020 | 0.0039 |
| Consolidation | 653 | 0.7980 | 0.1565 | 0.3333 | 0.0015 | 0.0030 |
| Edema | 353 | 0.8531 | 0.1571 | 0.1111 | 0.0028 | 0.0055 |
| Emphysema | 285 | 0.7444 | 0.1977 | 0.7170 | 0.1333 | 0.2249 |
| Fibrosis | 204 | 0.7863 | 0.0810 | 0.2963 | 0.0392 | 0.0693 |
| Pleural_Thickening | 446 | 0.7815 | 0.1340 | 0.3077 | 0.0090 | 0.0174 |
| Hernia | 19 | 0.7646 | 0.1946 | 0.5000 | 0.0526 | 0.0952 |
| **Mean / Aggregate** | — | **0.7793** | **0.2071** | — | — | **0.1362** (Macro) / **0.2402** (Micro) |

**Observation:** Ranking (ROC-AUC = 0.7793) is strong, but fixed thresholding at `0.50` collapses recall/F1 on low-prevalence classes (Pneumonia F1=0.0000, Consolidation F1=0.0030, Pneumothorax F1=0.0039, Edema F1=0.0055).

---

## 4. `op_threshs` Audit (`results/op_threshs_audit.json`)

Both TorchXRayVision models expose `op_threshs`, and TorchXRayVision's `forward()` applies `op_norm(out, self.op_threshs)` internally so that each class's raw operating threshold maps to `0.50` in the returned probabilities:
- **`densenet121-res224-nih`:** `op_threshs` exposed for 14 NIH classes (indices 0–13; indices 14–17 are `nan` for unused slots):
  - Atelectasis `0.0391`, Consolidation `0.0035`, Infiltration `0.1140`, Pneumothorax `0.0057`, Edema `0.0005`, Emphysema `0.0019`, Fibrosis `0.0120`, Effusion `0.0387`, Pneumonia `0.0037`, Pleural_Thickening `0.0147`, Cardiomegaly `0.0161`, Nodule `0.0542`, Mass `0.0372`, Hernia `0.0004`.
- **`resnet50-res512-all`:** `op_threshs` exposed for 16 of 18 classes (indices 14 `Lung Lesion` and 17 `Enlarged Cardiomediastinum` are `nan`):
  - Range `0.5021` (Hernia) to `0.5379` (Infiltration).

---

## 5. Preprocessing Comparison: `ml/ensemble.py` vs `ml/dataset.py`

| Aspect | `ml/ensemble.py` (Served Path) | `ml/dataset.py` (Training/Eval Path) |
| :--- | :--- | :--- |
| **Color Channels** | Single-channel grayscale (`img.mean(2)`, shape `(1, H, W)`) | 3-channel RGB (`img.convert('RGB')`, shape `(3, 224, 224)`) |
| **Intensity Range** | `[-1024, 1024]` via `xrv.datasets.normalize(img_np, 255)` | `[0, 1]` via `ToTensor()`, then ImageNet z-score |
| **Normalization** | Linear rescaling `(x / 255.0 - 0.5) * 2048` | Channel-wise `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]` |
| **Cropping** | `xrv.datasets.XRayCenterCrop()` (center square crop before resize) | None (direct squashing resize) |
| **Spatial Resolution** | Dual-scale: `224x224` (DenseNet-121) and `512x512` (ResNet-50) | Single-scale: `224x224` |
| **Augmentation (Train)** | Inference only (no augmentation) | `RandomHorizontalFlip()`, `RandomRotation(7)` |

---

## 6. Additional Codebase Findings

1. **`test_full_system.py` failure:** Fails on `assert health["model_loaded"] is True` (`KeyError: 'model_loaded'`) because `/api/health` in `backend/main.py` was previously updated and no longer returns `model_loaded`.
2. **Silent fallback in `ensemble.aggregate_outputs`:** `r_val = d_val` silently copies DenseNet's score when a pathology is missing from ResNet instead of reporting/renormalizing weights.
3. **Misleading metadata in `backend/service.py` & `README.md`:** `service.py` returns `threshold_type: "clinical_calibrated_cutoff"` for an uncalibrated `0.50` cutoff, has no input-quality/OOD check (allowing non-X-ray images to receive disease predictions), and `README.md` claims "built from scratch" for served models.

---

## 7. Proposed Phase 2 Changes (Awaiting Approval)

1. **Input-quality & OOD guard in `backend/service.py`:** Check grayscale consistency, minimum size, aspect ratio, and intensity distribution; evaluate TorchXRayVision autoencoder OOD reconstruction error if available; return `input_quality` + warning and suppress disease findings for rejected inputs.
2. **Low-confidence rule:** Explicitly report weak/inconclusive probabilities instead of naming a disease when all scores are low.
3. **Per-class thresholds (`models/thresholds.json`):** Tune per-class thresholds on the validation split (e.g., maximizing F1 or Youden's J) rather than using a fixed `0.50` cutoff, keeping the UI slider as an override.
4. **Fix `ensemble.aggregate_outputs`:** Stop silently copying `d_val` to `r_val` when a pathology is absent from ResNet; handle/report missing model outputs explicitly.
5. **Honest API metadata & `model_info`:** Replace `"clinical_calibrated_cutoff"` and add `model_info` describing the served TorchXRayVision weights and their training datasets; update `test_full_system.py` to match `/api/health`.
6. **Update `README.md`:** Accurately document the served TorchXRayVision weights (`densenet121-res224-nih`, `resnet50-res512-all`), Grad-CAM, and which components are original work.
7. **Add Phase 2 tests:** Verify all-black, random noise, and non-medical photos are rejected/flagged while real X-rays return predictions.
