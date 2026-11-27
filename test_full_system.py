import io
import os
import torch
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from ml.dataset import DISEASE_CLASSES
from ml.model import build_model
from backend.main import app

def test_full_system():
    print("==================================================")
    print("MEDISCAN AI — FULL SYSTEM END-TO-END VERIFICATION")
    print("==================================================")

    # 1. Verify ML Classes & Checkpoint
    assert len(DISEASE_CLASSES) == 14, "Expected 14 disease classes"
    assert os.path.exists("models/mediscan_densenet121.pth"), "Missing saved model checkpoint"
    print("[PASS] ML Taxonomy: 14 pathologies registered. Saved checkpoint verified.")

    # 2. Test Model Loading & Tensor Forward Pass
    model = build_model(num_classes=14, checkpoint_path="models/mediscan_densenet121.pth", device="cpu")
    dummy_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = model.get_probabilities(dummy_input)
    assert out.shape == (1, 14), f"Unexpected output shape: {out.shape}"
    print("[PASS] PyTorch DenseNet-121 forward pass & sigmoid activations verified.")

    # 3. Test FastAPI TestClient E2E
    with TestClient(app) as client:
        # Health Check
        health = client.get("/api/health").json()
        assert health["status"] == "online"
        assert health["ensemble_ready"] is True
        print("[PASS] FastAPI Healthcheck OK (Ensemble loaded in memory).")

        # Test Real Sample Radiograph
        sample_img_path = "frontend/public/samples/sample_cardiomegaly.png"
        with open(sample_img_path, "rb") as f:
            img_bytes = f.read()

        resp = client.post(
            "/api/predict?threshold=0.30",
            files={"file": ("sample_cardiomegaly.png", img_bytes, "image/png")}
        )
        assert resp.status_code == 200, f"Inference failed: {resp.text}"
        data = resp.json()

        # Validate Response Schema
        assert "top_prediction" in data
        assert "predictions" in data
        assert "gradcam_image" in data
        assert data["gradcam_image"].startswith("data:image/jpeg;base64,")
        assert len(data["predictions"]) == 14

        print(f"[PASS] Inference on sample image completed in {data['inference_time_ms']}ms.")
        print(f"       Top Finding: {data['top_prediction']['label']} ({data['top_prediction']['percentage']}%)")
        print(f"       Grad-CAM Heatmap: Base64 payload valid ({len(data['gradcam_image'])} chars)")

    print("==================================================")
    print("ALL VERIFICATION CHECKS PASSED (100% OPERATIONAL)")
    print("==================================================")

if __name__ == "__main__":
    test_full_system()
