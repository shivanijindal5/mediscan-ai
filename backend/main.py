import os
import sys
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

# Ensure project root is in sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    from backend.service import ModelService, DISCLAIMER_TEXT
except ImportError:
    from service import ModelService, DISCLAIMER_TEXT

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB limit for public hosting
FRONTEND_DIST_DIR = os.path.join(ROOT_DIR, "frontend", "dist")
FRONTEND_INDEX = os.path.join(FRONTEND_DIST_DIR, "index.html")
PUBLIC_MODE = os.getenv("PUBLIC_MODE") == "1"

model_service = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model_service
    model_service = ModelService()
    yield


app = FastAPI(
    title="MediScan AI Backend",
    description="Multi-Disease Detection & Grad-CAM Analysis for Medical Imaging (Educational/Research)",
    version="2.0.0",
    lifespan=lifespan,
    docs_url=None if PUBLIC_MODE else "/docs",
    redoc_url=None if PUBLIC_MODE else "/redoc",
    openapi_url=None if PUBLIC_MODE else "/openapi.json",
)

# Same-origin by default; extend via comma-separated CORS_ORIGINS env var
cors_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


@app.get("/api/health")
def health_check():
    ensemble_ready = (
        model_service is not None
        and model_service.ensemble is not None
        and model_service.ensemble.models.get("densenet121") is not None
    )
    return {
        "status": "online",
        "service": "MediScan AI",
        "device": model_service.device if model_service else "unknown",
        "ensemble_ready": ensemble_ready,
        "ensemble_weights": model_service.ensemble.weights if model_service else {},
        "model_status": model_service.ensemble.status if model_service else {},
        "classes_count": len(model_service.classes) if model_service else 0,
        "disclaimer": DISCLAIMER_TEXT,
    }


@app.post("/api/predict")
def predict_image(
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(None, ge=0.01, le=0.99),
    target_class: Optional[str] = Query(None),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a valid image (PNG/JPEG).")

    contents = file.file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image file exceeds max limit of 10MB.")

    try:
        results = model_service.predict(contents, threshold=threshold, target_class=target_class)
        return results
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        print(f"[Error] Inference failure: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": "Inference failure", "detail": str(e)},
        )


# Serve built React frontend (frontend/dist) if present; otherwise keep API-only mode
if os.path.isfile(FRONTEND_INDEX):
    assets_dir = os.path.join(FRONTEND_DIST_DIR, "assets")
    if os.path.isdir(assets_dir):
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/")
    def serve_root():
        return FileResponse(FRONTEND_INDEX)

    @app.get("/{full_path:path}")
    def serve_spa_or_static(full_path: str):
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found.")
        dist_real = os.path.realpath(FRONTEND_DIST_DIR)
        candidate = os.path.realpath(os.path.join(dist_real, full_path))
        if candidate.startswith(dist_real + os.sep) and os.path.isfile(candidate):
            return FileResponse(candidate)
        return FileResponse(FRONTEND_INDEX)
else:
    print(f"[Backend] Built frontend not found at {FRONTEND_DIST_DIR}; running in API-only mode.")


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    host = "0.0.0.0" if os.getenv("HOST") == "0.0.0.0" else "127.0.0.1"
    uvicorn.run(app, host=host, port=port, reload=False)
