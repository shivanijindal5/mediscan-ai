# MediScan AI — Intelligent Multi-Disease Detection from Medical Imaging

A full-stack deep-learning medical imaging application for multi-label chest radiograph (X-ray) analysis. The served backend uses **pretrained TorchXRayVision models** (`densenet121-res224-nih` and `resnet50-res512-all`) combined in a weighted ensemble with **Grad-CAM** visual explainability, wrapped in a custom **FastAPI** and **React + Vite** application.

> **Disclaimer:** For educational and research demonstration purposes only. Not certified for medical diagnosis or clinical decision making.

### What Is Pretrained vs. Original Work
- **Pretrained Models (Third-Party Weights):** The served `/api/predict` endpoint runs TorchXRayVision `densenet121-res224-nih` (60% weight, trained on NIH ChestX-ray14) and `resnet50-res512-all` (40% weight, trained on multi-center CXR datasets), plus `ResNetAE(weights="101-elastic")` for optional out-of-distribution (OOD) detection.
- **Original Engineering Work:** FastAPI inference & input-quality service (`backend/`), React + Vite clinical UI (`frontend/`), multi-scale ensemble & pathology mapping (`ml/ensemble.py`), Grad-CAM heatmap overlay (`ml/gradcam.py`), patient-disjoint dataset filtering/splitting (`ml/dataset.py`), strict checkpoint & evaluation scripts (`ml/model.py`, `ml/evaluate.py`, `ml/evaluate_app.py`, `ml/tune_thresholds.py`), and the custom training pipeline (`ml/train.py`).
- **Input-Quality Limitations:** Pre-inference checks validate grayscale consistency, minimum resolution, aspect ratio, intensity contrast, and autoencoder reconstruction MSE. **Simple heuristics cannot reliably reject other-body-part X-rays (e.g., hand, knee) or CT slices.**

---

## 1. Project Overview & Problem Statement

Chest radiography is one of the most common medical imaging examinations in clinical diagnostics. However, a single chest radiograph often presents multiple co-occurring pathologies (e.g., Cardiomegaly accompanied by Pleural Effusion or Atelectasis). 

**MediScan AI** addresses this challenge by formulating diagnosis as an independent **multi-label classification** task across the 14 standard pathologies defined in the **NIH ChestX-ray14** dataset, accompanied by transparent **Grad-CAM** visual attention overlays.

---

## 2. Features

- **Multi-Label Pathology Classification**: Predicts independent probabilities for 14 lung & cardiac conditions simultaneously.
- **Explainable AI (Grad-CAM)**: Generates gradient-weighted class activation maps illustrating anatomical regions driving each diagnostic prediction.
- **Interactive Decision Thresholding**: Allows real-time adjustment of classification thresholds to explore subtle findings vs high-confidence detections.
- **Target Finding Inspection**: Allows dynamically switching the explainability heatmap to inspect model attention for any of the 14 disease classes.
- **Zero Data Leakage Architecture**: Enforces patient-level grouping during dataset splitting so images from the same patient never cross between training, validation, and testing splits.
- **Client-Side Scan History**: Preserves past radiographic analyses locally in browser storage for session recall.
- **Sample Radiographs Included**: 1-click test radiographic patterns for quick verification and demonstrations.

---

## 3. End-to-End System Architecture

```text
       ┌────────────────────────────────────────────────────────┐
       │                 React + Vite Frontend                  │
       │   - Drag-and-Drop Radiograph Upload & Preview          │
       │   - Interactive Confidence Bars & Threshold Slider     │
       │   - Side-by-Side Grad-CAM Heatmap Visualizer           │
       └───────────────────────────┬────────────────────────────┘
                                   │ HTTP POST /api/predict (multipart/form-data)
                                   ▼
       ┌────────────────────────────────────────────────────────┐
       │                     FastAPI Backend                    │
       │   - Image Validation & 224x224 Tensor Preprocessing    │
       │   - Singleton Model In-Memory Serving (Fast Inference) │
       │   - Native PyTorch Grad-CAM Generator & Colormap Blend │
       └───────────────────────────┬────────────────────────────┘
                                   │
                                   ▼
       ┌────────────────────────────────────────────────────────┐
       │              PyTorch Deep Learning Engine              │
       │   - Architecture: DenseNet-121 (CheXNet Benchmark)     │
       │   - Loss Formulation: BCEWithLogitsLoss (Multi-label)  │
       │   - Sigmoid Multi-Hot Confidence Outputs (14 classes)  │
       └────────────────────────────────────────────────────────┘
```

---

## 4. Dataset & Pathologies

Targeted against the **NIH ChestX-ray14** dataset standard taxonomy:
1. `Atelectasis`
2. `Cardiomegaly`
3. `Consolidation`
4. `Edema`
5. `Effusion`
6. `Emphysema`
7. `Fibrosis`
8. `Hernia`
9. `Infiltration`
10. `Mass`
11. `Nodule`
12. `Pleural_Thickening`
13. `Pneumonia`
14. `Pneumothorax`

### Patient-Aware Data Splitting
To eliminate optimistic performance bias caused by correlation among multiple scans of the same individual, `ml/dataset.py` groups samples strictly by `Patient ID`:
- **Train Split**: 70% of unique patients
- **Validation Split**: 15% of unique patients
- **Test Split**: 15% of unique patients

---

## 5. Model Architecture & Training

- **Backbone**: `DenseNet-121` with custom classifier head `nn.Linear(1024, 14)`.
- **Input Dimensions**: $3 \times 224 \times 224$, ImageNet normalized ($\mu=[0.485, 0.456, 0.406], \sigma=[0.229, 0.224, 0.225]$).
- **Criterion**: `nn.BCEWithLogitsLoss()` (independent binary cross-entropy per finding).
- **Optimizer**: Adam ($\text{lr} = 10^{-4}$) with `ReduceLROnPlateau` scheduler.
- **Explainability**: PyTorch backward hook on `features.denseblock4` activation maps.

---

## 6. Project Structure

```text
mediscan-ai/
├── ml/
│   ├── dataset.py          # NIH ChestX-ray14 loader & patient-aware splits
│   ├── model.py            # DenseNet-121 multi-label architecture
│   ├── train.py            # Training & validation loop + checkpointing
│   ├── evaluate.py         # Per-class ROC-AUC, F1, precision, recall
│   └── gradcam.py          # Native PyTorch Grad-CAM implementation
├── backend/
│   ├── main.py             # FastAPI application & REST endpoints
│   └── service.py          # Preprocessing, inference singleton, & Grad-CAM
├── frontend/
│   ├── src/
│   │   ├── components/     # Navbar, Disclaimer, UploadZone, ResultsView, GradCamViewer, HistoryDrawer
│   │   ├── App.jsx         # Main UI workflow & state orchestration
│   │   ├── main.jsx        # React root mount
│   │   └── index.css       # Tailwind entry point
│   ├── public/samples/     # Demo radiographic images
│   ├── package.json
│   └── vite.config.js
├── models/
│   ├── .gitkeep
│   └── mediscan_densenet121.pth  # Real saved model checkpoint
├── requirements.txt        # Python backend & ML dependencies
├── test_full_system.py     # Automated end-to-end integration test
├── test_backend_api.py     # FastAPI endpoints test
├── test_ml_pipeline.py     # ML training, evaluation, and inference test
└── README.md
```

---

## 7. Quickstart Guide

### Prerequisites
- Python 3.10+
- Node.js 18+ and npm

### 1. Install Backend & ML Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Comprehensive Test Suite
```bash
python test_full_system.py
```

### 3. Start the FastAPI Backend
```bash
python backend/main.py
```
*The backend starts at `http://localhost:8000` with Swagger docs at `http://localhost:8000/docs`.*

### 4. Start the React Frontend
```bash
cd frontend
npm install
npm run dev
```
*Open `http://localhost:5173` in your browser.*

---

## 8. REST API Endpoints

### `GET /api/health`
Checks backend readiness, active hardware device (CPU/CUDA), and model status.

### `POST /api/predict`
Accepts a radiograph file upload and returns multi-label probabilities and Grad-CAM visualization.

**Query Parameters:**
- `threshold` *(float, optional, default: 0.35)*: Clinical detection threshold.
- `target_class` *(string, optional)*: Specific disease to generate Grad-CAM for.

**Sample JSON Response:**
```json
{
  "top_prediction": {
    "label": "Cardiomegaly",
    "raw_label": "Cardiomegaly",
    "confidence": 0.7421,
    "percentage": 74.2,
    "risk_level": "High",
    "is_detected": true
  },
  "has_findings": true,
  "threshold_used": 0.35,
  "explained_finding": "Cardiomegaly",
  "gradcam_image": "data:image/jpeg;base64,...",
  "predictions": [
    { "label": "Cardiomegaly", "confidence": 0.7421, "percentage": 74.2, "risk_level": "High", "is_detected": true },
    { "label": "Effusion", "confidence": 0.4120, "percentage": 41.2, "risk_level": "Moderate", "is_detected": true },
    { "label": "Atelectasis", "confidence": 0.1830, "percentage": 18.3, "risk_level": "Low", "is_detected": false }
  ],
  "inference_time_ms": 48.2
}
```

---

## 9. Limitations & Medical Disclaimer

> **IMPORTANT MEDICAL DISCLAIMER**: MediScan AI is an educational and academic engineering research prototype designed to demonstrate deep learning and computer vision architectures. It is **not** a certified medical diagnostic device and must never be used for clinical diagnosis, patient management, or medical decision making. Always consult a qualified licensed radiologist.
