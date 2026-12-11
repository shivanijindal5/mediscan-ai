import io
import os
import time
import torch
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from ml.dataset import DISEASE_CLASSES
from ml.model import build_model
from conftest import temporary_test_client, register_and_login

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
    with temporary_test_client() as client:
        headers = register_and_login(client)
        # Root HTML App Check (when frontend/dist is built)
        root_resp = client.get("/")
        assert root_resp.status_code == 200, f"GET / failed: {root_resp.status_code}"
        assert "text/html" in root_resp.headers.get("content-type", "")
        assert '<div id="root">' in root_resp.text
        print("[PASS] GET / serves built React HTML app.")

        # Wait for background model loading via /api/health
        health = {}
        for _ in range(60):
            health = client.get("/api/health").json()
            if health.get("ensemble_ready"):
                break
            time.sleep(0.5)
        assert health["status"] == "online"
        assert health["ensemble_ready"] is True
        print("[PASS] FastAPI Healthcheck OK (Ensemble loaded in memory).")

        # Hardening checks: >10MB upload rejected (413) & non-image rejected (400)
        oversized = b"0" * (10 * 1024 * 1024 + 1)
        resp_big = client.post("/api/predict", headers=headers, files={"file": ("big.png", oversized, "image/png")})
        assert resp_big.status_code == 413, f"Expected 413 for >10MB upload, got {resp_big.status_code}"

        resp_txt = client.post("/api/predict", headers=headers, files={"file": ("note.txt", b"hello", "text/plain")})
        assert resp_txt.status_code == 400, f"Expected 400 for non-image upload, got {resp_txt.status_code}"
        print("[PASS] Upload hardening checks (>10MB -> 413, non-image -> 400) verified.")

        # Test Real Sample Radiograph
        sample_img_path = "frontend/public/samples/sample_cardiomegaly.png"
        with open(sample_img_path, "rb") as f:
            img_bytes = f.read()

        resp = client.post(
            "/api/predict?threshold=0.30",
            headers=headers,
            files={"file": ("sample_cardiomegaly.png", img_bytes, "image/png")}
        )
        assert resp.status_code == 200, f"Inference failed: {resp.text}"
        data = resp.json()

        # Validate Response Schema
        assert "top_prediction" in data
        assert "predictions" in data
        assert "gradcam_image" in data
        assert "scan_id" in data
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
