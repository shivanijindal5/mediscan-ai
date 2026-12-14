# MediScan AI — Intelligent Multi-Disease Detection from Medical Imaging

A full-stack deep-learning medical imaging application for multi-label chest radiograph (X-ray) analysis. The served backend uses **pretrained TorchXRayVision models** (`densenet121-res224-nih` and `resnet50-res512-all`) combined in a weighted ensemble with **Grad-CAM** visual explainability, wrapped in a custom **FastAPI** and **React + Vite** application.

> **Disclaimer:** For educational and research demonstration purposes only. Not certified for medical diagnosis or clinical decision making.

### What Is Pretrained vs. Original Work
- **Pretrained Models (Third-Party Weights):** The served `/api/predict` endpoint runs TorchXRayVision `densenet121-res224-nih` (60% weight, trained on NIH ChestX-ray14) and `resnet50-res512-all` (40% weight, trained on multi-center CXR datasets), plus `ResNetAE(weights="101-elastic")` for optional out-of-distribution (OOD) detection.
- **Original Engineering Work:** FastAPI inference & input-quality service (`backend/`), React + Vite research UI (`frontend/`), multi-scale ensemble & pathology mapping (`ml/ensemble.py`), Grad-CAM heatmap overlay (`ml/gradcam.py`), patient-disjoint dataset filtering/splitting (`ml/dataset.py`), strict checkpoint & evaluation scripts (`ml/model.py`, `ml/evaluate.py`, `ml/evaluate_app.py`, `ml/tune_thresholds.py`), and the custom training pipeline (`ml/train.py`).
- **Input-Quality Limitations:** Pre-inference checks validate grayscale consistency, minimum resolution, aspect ratio, intensity contrast, and autoencoder reconstruction MSE. **Simple heuristics cannot reliably reject other-body-part X-rays (e.g., hand, knee) or CT slices.**

---

## 1. Project Overview & Problem Statement

Chest radiography is one of the most common medical imaging examinations in radiology. A single chest radiograph often presents multiple co-occurring pathologies (e.g., Cardiomegaly accompanied by Pleural Effusion or Atelectasis).

**MediScan AI** is a research decision-support prototype that formulates this problem as an independent **multi-label classification** task across the 14 standard pathologies defined in the **NIH ChestX-ray14** dataset, accompanied by **Grad-CAM** visual attention overlays.

---

## 2. Features

- **Multi-Label Pathology Classification**: Predicts independent probabilities for 14 lung & cardiac conditions simultaneously.
- **Explainable AI (Grad-CAM)**: Generates gradient-weighted class activation maps illustrating anatomical regions driving each model prediction.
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

## 7. Run the Demo

### Prerequisites
- Python 3.10+
- Node.js 18+ and npm

### 1. Environment & Dependencies
Copy `.env.example` to `.env` and set a strong `SECRET_KEY` (the backend fails on startup if `SECRET_KEY` is missing):
```bash
cp .env.example .env
python -c "import secrets; print(secrets.token_urlsafe(32))"
```
Key `.env` variables:
- `SECRET_KEY` *(required)*: JWT signing secret (no default).
- `ALGORITHM` *(default: `HS256`)*
- `ACCESS_TOKEN_EXPIRE_MINUTES` *(default: `30`)*
- `REFRESH_TOKEN_EXPIRE_DAYS` *(default: `7`)*
- `DATABASE_URL` *(default: `sqlite:///./backend/mediscan.db`; configurable for PostgreSQL)*
- `STORAGE_DIR` *(default: `./backend/storage`; stores per-user scans at `scans/<user_id>/<scan_id>/`)*
- `COOKIE_SECURE` *(default: `false`; set `true` behind HTTPS)*
- `CORS_ORIGINS` *(default: `http://localhost:5173,http://127.0.0.1:5173`)*

```bash
pip install -r requirements.txt
cd frontend && npm install && cd ..
```

### 2. Start Single-Process App (Recommended)
Build the frontend once and serve both UI and API from FastAPI:
```bash
cd frontend && npm run build && cd .. && python backend/main.py
```
Open `http://localhost:8000` in your browser.

*(For frontend hot-reload during development, run `python backend/main.py` in Terminal 1 and `cd frontend && npm run dev` in Terminal 2 on `http://localhost:5173`, which proxies `/api` to port `8000`.)*

### 3. Share a Temporary Public Link
With the single-process server running on port `8000`, start a Cloudflare quick tunnel:
```bash
cloudflared tunnel --url http://localhost:8000
```
For public exposure, you can hide `/docs` and `/redoc` by setting `PUBLIC_MODE=1` before starting `python backend/main.py` (and set `HOST=0.0.0.0` only when binding for containers/LAN). Uploads are capped at 10 MB and CORS is same-origin by default (extend via `CORS_ORIGINS`).

### Deploy to Render (Single-Container Docker)
1. Push the `deploy` branch to GitHub (`git push -u origin deploy`).
2. In the [Render Dashboard](https://dashboard.render.com/), click **New +** → **Web Service** and connect `shivanijindal5/mediscan-ai` (branch: `deploy`).
3. Configure the service:
   - **Language / Runtime:** `Docker` (uses `./Dockerfile`)
   - **Instance Type:** **Standard (2 GB RAM, 1 CPU)** — *required because loading DenseNet-121 + ResNet-50 + ResNetAE uses ~822–995 MB RSS; 512 MB Free/Starter plans will run out of memory.*
   - **Health Check Path:** `/api/health`
   - **Environment Variables:** `PUBLIC_MODE=1`, `HOST=0.0.0.0` (Render sets `PORT` automatically).
4. Once live, open `https://<your-service>.onrender.com/`, verify `GET /api/health` returns `"ensemble_ready": true`, and confirm `/docs` returns `404`.

### 4. Four NIH ChestX-ray14 Demo Images (in UI)
| Demo Button | File (`frontend/public/samples/`) | Ground-Truth | Expected Prototype Output (with `models/thresholds.json`) |
| :--- | :--- | :--- | :--- |
| **NIH: Cardiomegaly** | `nih_cardiomegaly.png` | Cardiomegaly | Accepted (`status=ok`); Low confidence — highest: `Cardiomegaly (39.9%)` (below `0.42` cutoff) |
| **NIH: Effusion** | `nih_effusion.png` | Effusion | Accepted (`status=ok`); Finding detected: `Effusion (59.1%)` (`has_findings=true`) |
| **NIH: Pneumothorax** | `nih_pneumothorax.png` | Pneumothorax | Accepted (`status=ok`); Low confidence — highest: `Effusion (37.7%)` |
| **NIH: No Finding** | `nih_normal.png` | No Finding | Accepted (`status=ok`); Low confidence — highest: `Fibrosis (32.8%)` |

*(Three legacy synthetic geometric patterns are also kept in `frontend/public/samples/` and flag `status=warning` under the OOD gate.)*

### 5. Run Tests
```bash
pytest test_auth.py test_scans.py test_reports.py test_doctor_review.py -v
python test_phase1_audit.py
python test_phase2_serving.py
python test_full_system.py
python test_ml_pipeline.py
```

### Creating an Admin User
Promote an existing user or create a new admin via CLI (no hard-coded password):
```bash
python backend/scripts/create_admin.py --email admin@example.com --password YourStrongPassword1
```
*(Note: Database tables are created automatically via SQLAlchemy `Base.metadata.create_all`; future schema changes will require a migration tool such as Alembic.)*

---

## 8. Authentication & REST API Endpoints

### Authentication Flow
- Passwords are hashed with **bcrypt** (`passlib`). Plaintext passwords are never stored or logged.
- `POST /api/auth/login` (rate-limited to **5 attempts/min per IP**) returns a short-lived **JWT access token** (held in **React memory only**, not `localStorage`) and sets a **refresh token** in an **`httpOnly`, `SameSite=Lax`** cookie scoped to `/api/auth`.
- On page reload, the frontend calls `POST /api/auth/refresh` once to restore the session. On `401`, `apiFetch` attempts one refresh and retries before redirecting to `/login`.
- `POST /api/auth/logout` revokes the refresh token's `jti` in the `revoked_tokens` table and clears the cookie.

### Auth Endpoints
- `POST /api/auth/register` — Register a `patient` account (validates email & password: min 8 chars, 1 letter, 1 number; blocks self-registration as `doctor` or `admin`).
- `POST /api/auth/login` — Authenticate and issue access token + `httpOnly` refresh cookie.
- `POST /api/auth/refresh` — Rotate refresh token and issue a new access token.
- `POST /api/auth/logout` — Revoke refresh token and clear cookie.
- `GET /api/auth/me` — Return current authenticated user (`Authorization: Bearer <token>`).

### `GET /api/health`
Checks backend readiness, active hardware device (CPU/CUDA), and ensemble status.

### `POST /api/predict` *(Protected — requires `Authorization: Bearer <token>`)*
Accepts a radiograph file upload, saves the scan + Grad-CAM for the authenticated user under `STORAGE_DIR/scans/<user_id>/<scan_id>/`, and returns `scan_id`, `input_quality`, `model_info`, multi-label probabilities, and Grad-CAM visualization.

### Scan History ("My Reports") & Admin Endpoints
- `GET /api/scans?limit=&offset=&finding=` — Paginated list of the current user's scans (newest first).
- `GET /api/scans/stats` — Summary counts (`total_scans`, `scans_last_7_days`, `finding_counts`, `most_common_finding`, `low_confidence_count`).
- `GET /api/scans/{id}` — Full scan details (returns `404` for scans owned by other users).
- `GET /api/scans/{id}/image` & `GET /api/scans/{id}/gradcam` — Auth-protected image streaming with path-traversal checks.
- `GET /api/scans/{id}/report` — Generates and downloads an A4 PDF report (`reportlab`, rate-limited 10/min) containing scan metadata, side-by-side radiograph and Grad-CAM heatmap, findings summary, full 14-class probability table, input quality/OOD summary, model limitations, user notes, and medical disclaimer.
- `PATCH /api/scans/{id}` — Update scan `notes`.
- `DELETE /api/scans/{id}` — Delete scan DB row and files on disk.
- `GET /api/admin/users` — Admin-only endpoint to list registered users.
- `PATCH /api/admin/users/{id}/role` — Admin-only endpoint to update a user's role (`patient`, `doctor`, `admin`).

### Doctor Sharing, Reviews & Access Log
New database tables added via `Base.metadata.create_all`: `scan_shares`, `scan_reviews`, and `access_logs`.

- `GET /api/doctors?query=` — Search active doctors by name or exact email (minimum 3 characters; returns `id`, `full_name`, and `masked_email` only).
- `POST /api/scans/{id}/shares` — Owner shares a scan with an active doctor (`{doctor_id}`); reactivates a previously revoked share without duplicating rows.
- `GET /api/scans/{id}/shares` — Owner lists active shares for a scan.
- `DELETE /api/scans/{id}/shares/{doctor_id}` — Owner revokes a doctor's share immediately.
- `GET /api/scans/{id}/reviews` — Owner views all doctor reviews submitted on their scan (preserved even after revocation).
- `GET /api/scans/{id}/access-log` — Owner views the audit log (`share`, `revoke`, `view`, `review`) with actor name, role, and timestamp.
- `GET /api/doctor/stats` — Doctor-only summary (`total_shared`, `reviewed_count`, `pending_count`).
- `GET /api/doctor/shared-scans?limit=&offset=&reviewed=` — Doctor-only list of scans with an active share to the current doctor (exposes patient `full_name` only; omits patient `email` and `notes`).
- `GET /api/doctor/shared-scans/{scan_id}` — Doctor-only full scan details (requires an active share, else `404`; records a `view` entry in `access_logs`).
- `GET /api/doctor/shared-scans/{scan_id}/image` & `/gradcam` — Doctor-only authenticated image streaming (requires an active share, else `404`).
- `PUT /api/doctor/shared-scans/{scan_id}/review` — Doctor-only create/update review (`overall_assessment`: `agree` | `partially_agree` | `disagree`, per-finding `verdict`: `confirmed` | `rejected` | `uncertain`, `comment` up to 2000 chars; records `review` in `access_logs`).

### Role Permissions Matrix
| Capability | Patient | Doctor | Admin |
| :--- | :---: | :---: | :---: |
| Upload & analyze own scans (`/api/predict`) | Yes | Yes | Yes |
| View, edit notes, download PDF, delete own scans | Yes | Yes | Yes |
| Share/revoke own scans & view access log | Yes | Yes | Yes |
| Access `/api/doctor/*` & submit clinical reviews | No (`403`) | Active shares only | No (`403`) |
| View another user's private scan content | No (`404`) | Active shares only (`404` otherwise) | No (`404`) |
| Manage user roles (`/api/admin/users*`) | No (`403`) | No (`403`) | Yes |

> **Privacy Note:** Uploaded radiographs and Grad-CAM heatmaps are stored privately per user under `STORAGE_DIR` and can be permanently deleted from **My Reports**. Scans are only visible to doctors explicitly granted an active share by the scan owner; revoking a share immediately removes the doctor's access (`404`) to scan details and image files, while any clinical review already submitted remains visible to the patient. Patient emails and private notes are never exposed to doctors, and every `share`, `revoke`, `view`, and `review` action is recorded in the scan's **Access Log**.

**Query Parameters:**
- `threshold` *(float, optional)*: Optional UI slider override; when omitted, uses per-class thresholds from `models/thresholds.json`.
- `target_class` *(string, optional)*: Specific disease to generate Grad-CAM for.

---

## 9. Limitations & Medical Disclaimer

### Known Limitations
- **Not an unseen-data evaluation:** The served `densenet121-res224-nih` and `resnet50-res512-all` models were trained on NIH ChestX-ray14 data, and `models/thresholds.json` was tuned on the NIH validation split. Reported metrics (`0.7793` mean ROC-AUC, `0.2682` test macro F1) are in-domain NIH numbers and do not measure generalization to external hospitals.
- **Input-quality gate limits:** The pre-inference guard checks grayscale consistency, minimum size (`>=128px`), aspect ratio (`<=2.5`), contrast (`std >= 15.0`), and `ResNetAE(101-elastic)` reconstruction MSE (`warn > 6492`, `reject > 8526`). **Simple heuristics and autoencoder MSE cannot reliably reject other-body-part X-rays (e.g., hand, knee) or CT slices.**
- **Research prototype only:** Low-prevalence classes (e.g., Pneumonia F1 `0.0840`) remain challenging, and Grad-CAM is an interpretability aid rather than localization ground truth.

> **IMPORTANT MEDICAL DISCLAIMER**: MediScan AI is an educational and academic engineering research decision-support prototype. It is **not** a certified medical device and must never be used for diagnosis, patient management, or medical decision making. Always consult a qualified licensed radiologist.

...
