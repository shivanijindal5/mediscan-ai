import os
import sys
import threading
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import Depends, FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

# Ensure project root is in sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    from backend.auth import get_current_user
    from backend.database import Base, engine
    from backend.models import User
    from backend.routes_auth import limiter, router as auth_router
    from backend.service import ModelService, DISCLAIMER_TEXT
except ImportError:
    from auth import get_current_user
    from database import Base, engine
    from models import User
    from routes_auth import limiter, router as auth_router
    from service import ModelService, DISCLAIMER_TEXT

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB limit for public hosting
FRONTEND_DIST_DIR = os.path.join(ROOT_DIR, "frontend", "dist")
FRONTEND_INDEX = os.path.join(FRONTEND_DIST_DIR, "index.html")
PUBLIC_MODE = os.getenv("PUBLIC_MODE") == "1"

model_service = None
model_load_error = None
predict_semaphore = threading.Semaphore(1)


def _load_models_bg():
    global model_service, model_load_error
    try:
        model_service = ModelService()
    except Exception as e:
        model_load_error = str(e)
        print(f"[Backend] Background model initialization failed: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    loader_thread = threading.Thread(target=_load_models_bg, daemon=True)
    loader_thread.start()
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

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Allow Vite dev origin(s) by default; extend via comma-separated CORS_ORIGINS env var
default_origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
extra_origins = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
cors_origins = list(dict.fromkeys(default_origins + extra_origins))
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)


@app.get("/api/health")
def health_check():
    ensemble_ready = (
        model_service is not None
        and model_service.ensemble is not None
        and model_service.ensemble.models.get("densenet121") is not None
    )
    return {
        "status": "online" if ensemble_ready else ("error" if model_load_error else "loading"),
        "service": "MediScan AI",
        "device": model_service.device if model_service else "initializing",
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
    current_user: User = Depends(get_current_user),
):
    if model_service is None:
        raise HTTPException(status_code=503, detail="Models are still loading, please try again shortly.")

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a valid image (PNG/JPEG).")

    contents = file.file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image file exceeds max limit of 10MB.")

    if not predict_semaphore.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Server busy, try again.")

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
    finally:
        predict_semaphore.release()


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
    uvicorn.run(app, host=host, port=port, reload=False, workers=1)
