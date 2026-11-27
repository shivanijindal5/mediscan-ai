import os
import sys
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Ensure project root is in sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

try:
    from backend.service import ModelService, DISCLAIMER_TEXT
except ImportError:
    from service import ModelService, DISCLAIMER_TEXT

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
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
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
        "disclaimer": DISCLAIMER_TEXT
    }

@app.post("/api/predict")
def predict_image(
    file: UploadFile = File(...),
    threshold: Optional[float] = Query(None, ge=0.01, le=0.99),
    target_class: Optional[str] = Query(None)
):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be a valid image (PNG/JPEG).")
    
    contents = file.file.read()
    if len(contents) == 0:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    
    if len(contents) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image file exceeds max limit of 15MB.")

    try:
        results = model_service.predict(contents, threshold=threshold, target_class=target_class)
        return results
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        print(f"[Error] Inference failure: {e}")
        return JSONResponse(
            status_code=500,
            content={"error": "Inference failure", "detail": str(e)}
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
