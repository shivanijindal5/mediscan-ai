# Model Card — MediScan AI (Research Decision-Support Prototype)

## 1. Models & Weights
- **Served Ensemble (`ml/ensemble.py`):**
  - **60% weight:** TorchXRayVision `densenet121-res224-nih` (`224×224` grayscale, pretrained on NIH ChestX-ray14).
  - **40% weight:** TorchXRayVision `resnet50-res512-all` (`512×512` grayscale, pretrained on multi-center CXR datasets: NIH, PadChest, RSNA, SIIM, VinDr).
  - **Disabled (0% weight):** EfficientNet-B0 (no verified ChestX-ray14 weights).
  - **OOD Detector (`backend/service.py`):** TorchXRayVision `ResNetAE(weights="101-elastic")` reconstruction MSE.
  - **Local Checkpoint (`models/mediscan_densenet121.pth`):** Legacy 1-epoch prototype checkpoint (`val_loss = 0.7041`, test mean ROC-AUC `0.5072`); **not served** by the backend.
- **Explainability:** Grad-CAM on DenseNet-121 `features.denseblock4` (`ml/gradcam.py`).

## 2. Data & Patient-Level Split
- **Dataset:** NIH ChestX-ray14 (`Data_Entry_2017.csv`: 112,120 rows across 30,805 patients, 14 pathologies).
- **Missing-File Filtering:** `filter_existing(df, img_dir)` removes 17,728 rows (15.81%) missing from disk **before** splitting, leaving **94,392** valid images.
- **Patient-Disjoint Split (`ml/dataset.py`, `seed=42`):**
  - Train: 66,146 rows (16,919 patients, 70%)
  - Validation (tuning set): 14,128 rows (3,625 patients, 15%)
  - Test (held-out): 14,118 rows (3,626 patients, 15%)

## 3. Key Metrics & Caveats
Evaluated on **14,118** held-out NIH test images (`results/eval_served_ensemble.json`, `results/test_split_thresholds_comparison.json`):
- **Mean Macro ROC-AUC:** `0.7793` | **Mean AP:** `0.2071`
  - Range: `0.6878` (Infiltration) to `0.8570` (Cardiomegaly), `0.8531` (Edema), `0.8528` (Effusion).
- **Fixed `0.50` Cutoff:** Macro F1 = `0.1362`, Micro F1 = `0.2402`.
- **Tuned `models/thresholds.json`:** Macro F1 = `0.2682`, Micro F1 = `0.3379` (tuning-set Macro F1 = `0.2699`).
- **Caveat:** Both `densenet121-res224-nih` and `resnet50-res512-all` were pretrained on NIH ChestX-ray14 data, and `models/thresholds.json` was tuned on the NIH validation split. This is **not** an external unseen-hospital evaluation.

## 4. Thresholds & Low-Confidence Rule
- TorchXRayVision models already apply `op_norm` inside `forward()`, so `op_threshs` are **not** re-applied.
- Default requests use `models/thresholds.json` (per-class cutoffs `0.35–0.42` tuned on NIH validation); the UI slider acts as an explicit override.
- When all scores fall below their cutoffs and the highest score is `< 0.40`, `low_confidence = true` is returned with an explicit weak-score notice.

## 5. Input-Quality & OOD Guard Limits
- **Heuristics:** Minimum dimension `>= 128px`, aspect ratio `<= 2.5`, mean RGB channel diff `<= 10.0`, intensity std `>= 15.0`.
- **Autoencoder OOD:** Cutoffs calibrated from 500 random NIH validation images (`results/ood_calibration_nih_val.json`): warn at **p95 (`6492.0`)**, reject at **p99 (`8526.0`)**.
- **Known Limitations:** Rejects 5/5 non-medical/invalid test images (`non_medical/`), **but accepted 2/2 monochrome non-chest proxy images (`other_radiographs/`)**. Simple heuristics and `ResNetAE` cannot reliably reject other-body-part X-rays (hand, knee) or CT slices. Intended strictly as an educational/research prototype, not for medical diagnosis.
