import io
from PIL import Image
from fastapi.testclient import TestClient
from backend.main import app

def test_api():
    print("=== TESTING FASTAPI BACKEND ===")
    with TestClient(app) as client:
        # 1. Health Check
        health_resp = client.get("/api/health")
        assert health_resp.status_code == 200, f"Health check failed: {health_resp.text}"
        data = health_resp.json()
        assert data["status"] == "online"
        assert data["model_loaded"] is True
        assert data["classes_count"] == 14
        print("[PASS] GET /api/health returned 200 OK and model is loaded.")

        # 2. Predict with valid image
        img = Image.new("RGB", (256, 256), color=(120, 120, 120))
        img_bytes = io.BytesIO()
        img.save(img_bytes, format="PNG")
        img_bytes.seek(0)

        predict_resp = client.post(
            "/api/predict?threshold=0.35",
            files={"file": ("test_chest_xray.png", img_bytes.getvalue(), "image/png")}
        )
        assert predict_resp.status_code == 200, f"Predict failed: {predict_resp.text}"
        pred_data = predict_resp.json()
        
        assert "top_prediction" in pred_data
        assert "predictions" in pred_data
        assert len(pred_data["predictions"]) == 14
        assert "gradcam_image" in pred_data
        assert pred_data["gradcam_image"].startswith("data:image/jpeg;base64,")
        assert "inference_time_ms" in pred_data
        print(f"[PASS] POST /api/predict returned valid predictions. Top finding: {pred_data['top_prediction']['label']} ({pred_data['top_prediction']['percentage']}%) in {pred_data['inference_time_ms']}ms")

        # 3. Invalid content type
        invalid_resp = client.post(
            "/api/predict",
            files={"file": ("test.txt", b"not an image", "text/plain")}
        )
        assert invalid_resp.status_code == 400
        print("[PASS] Rejected non-image file with 400 Bad Request.")

        # 4. Empty image
        empty_resp = client.post(
            "/api/predict",
            files={"file": ("empty.png", b"", "image/png")}
        )
        assert empty_resp.status_code == 400
        print("[PASS] Rejected empty upload with 400 Bad Request.")

        print("=== ALL BACKEND API TESTS PASSED SUCCESSFULLY ===")

if __name__ == "__main__":
    test_api()
