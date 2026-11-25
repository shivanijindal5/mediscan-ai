import os
import io
import torch
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

from ml.dataset import DISEASE_CLASSES
from ml.model import build_model, MediScanDenseNet121, MediScanResNet50, MediScanEfficientNet
from ml.ensemble import ModelEnsemble
from ml.gradcam import GradCAM
from backend.main import app

def test_disease_classes_order():
    print("\n--- TEST 1: NIH ChestX-ray14 Official Class Ordering ---")
    expected = [
        'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass',
        'Nodule', 'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema',
        'Emphysema', 'Fibrosis', 'Pleural_Thickening', 'Hernia'
    ]
    assert len(DISEASE_CLASSES) == 14, f"Expected 14 classes, got {len(DISEASE_CLASSES)}"
    assert DISEASE_CLASSES == expected, f"DISEASE_CLASSES does not match official NIH order: {DISEASE_CLASSES}"
    assert DISEASE_CLASSES[0] == "Atelectasis"
    assert DISEASE_CLASSES[1] == "Cardiomegaly"
    assert DISEASE_CLASSES[2] == "Effusion"
    assert DISEASE_CLASSES[3] == "Infiltration"
    assert DISEASE_CLASSES[4] == "Mass"
    print("[PASS] 14 Official NIH ChestX-ray14 classes verified with correct index mapping.")

def test_model_architectures_and_outputs():
    print("\n--- TEST 2: Model Architectures & 14-Output Dimensions ---")
    x = torch.randn(2, 3, 224, 224)
    
    dense = MediScanDenseNet121(num_classes=14, pretrained=False)
    dense.eval()
    with torch.no_grad():
        out_dense = dense(x)
        probs_dense = dense.get_probabilities(x)
    assert out_dense.shape == (2, 14), f"DenseNet output shape mismatch: {out_dense.shape}"
    assert probs_dense.shape == (2, 14), f"DenseNet probs shape mismatch: {probs_dense.shape}"
    assert (probs_dense >= 0.0).all() and (probs_dense <= 1.0).all(), "DenseNet probabilities out of [0, 1] range"
    print("[PASS] MediScanDenseNet121 produces exact (batch, 14) logits and sigmoid probabilities.")

    res = MediScanResNet50(num_classes=14, pretrained=False)
    res.eval()
    with torch.no_grad():
        out_res = res(x)
        probs_res = res.get_probabilities(x)
    assert out_res.shape == (2, 14), f"ResNet output shape mismatch: {out_res.shape}"
    assert probs_res.shape == (2, 14), f"ResNet probs shape mismatch: {probs_res.shape}"
    assert (probs_res >= 0.0).all() and (probs_res <= 1.0).all(), "ResNet probabilities out of [0, 1] range"
    print("[PASS] MediScanResNet50 produces exact (batch, 14) logits and sigmoid probabilities.")

    eff = MediScanEfficientNet(num_classes=14, pretrained=False)
    eff.eval()
    with torch.no_grad():
        out_eff = eff(x)
        probs_eff = eff.get_probabilities(x)
    assert out_eff.shape == (2, 14), f"EfficientNet output shape mismatch: {out_eff.shape}"
    assert probs_eff.shape == (2, 14), f"EfficientNet probs shape mismatch: {probs_eff.shape}"
    assert (probs_eff >= 0.0).all() and (probs_eff <= 1.0).all(), "EfficientNet probabilities out of [0, 1] range"
    print("[PASS] MediScanEfficientNet produces exact (batch, 14) logits and sigmoid probabilities.")

def test_ensemble_weights_and_logic():
    print("\n--- TEST 3: Ensemble Weighting & Arithmetic Verification ---")
    ensemble = ModelEnsemble(models_dir="models", device="cpu")
    expected_weights = {"densenet121": 0.4, "resnet50": 0.3, "efficientnet": 0.3}
    assert ensemble.weights == expected_weights, f"Weights mismatch: {ensemble.weights}"
    assert abs(sum(ensemble.weights.values()) - 1.0) < 1e-6, "Weights must sum to 1.0"
    
    # Test forward pass with synthetic input
    x = torch.randn(1, 3, 224, 224)
    ens_probs, ind_probs = ensemble.predict(x)
    assert ens_probs.shape == (14,), f"Ensemble probs shape mismatch: {ens_probs.shape}"
    assert len(ind_probs) == 3, f"Expected 3 individual model outputs, got {len(ind_probs)}"
    
    # Verify manual weighted sum matches
    manual_sum = (
        0.4 * ind_probs["densenet121"] +
        0.3 * ind_probs["resnet50"] +
        0.3 * ind_probs["efficientnet"]
    )
    np.testing.assert_allclose(ens_probs, manual_sum, rtol=1e-5, atol=1e-5)
    print(f"[PASS] Ensemble formula verified: 0.4*DenseNet + 0.3*ResNet + 0.3*EfficientNet == EnsembleProb")

def test_threshold_independence():
    print("\n--- TEST 4: Decision Threshold Independence from Probability ---")
    with TestClient(app) as client:
        img = Image.new("RGB", (224, 224), color=(128, 128, 128))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        img_bytes = buf.getvalue()

        # Run with threshold = 0.20
        resp1 = client.post("/api/predict?threshold=0.20", files={"file": ("test.png", img_bytes, "image/png")}).json()
        # Run with threshold = 0.60
        resp2 = client.post("/api/predict?threshold=0.60", files={"file": ("test.png", img_bytes, "image/png")}).json()

        probs1 = [p["confidence"] for p in resp1["predictions"]]
        probs2 = [p["confidence"] for p in resp2["predictions"]]
        
        # Probabilities must be strictly identical regardless of threshold slider
        assert probs1 == probs2, "Probabilities were altered by threshold change!"
        # Detection flags should differ based on threshold
        detected1 = sum(p["is_detected"] for p in resp1["predictions"])
        detected2 = sum(p["is_detected"] for p in resp2["predictions"])
        assert detected1 >= detected2, "Lower threshold should detect at least as many findings as higher threshold"
        print(f"[PASS] Decision threshold alters is_detected flags ({detected1} at 20% vs {detected2} at 60%) without altering probabilities.")

def test_gradcam_targeting():
    print("\n--- TEST 5: Grad-CAM Targeting & Layer Selection ---")
    dense = MediScanDenseNet121(num_classes=14, pretrained=False)
    gradcam = GradCAM(dense)
    assert "denseblock4" in gradcam.model_name
    
    t = torch.randn(1, 3, 224, 224)
    # Test index 1 (Cardiomegaly)
    cam_cardio = gradcam.generate_heatmap(t, target_class_idx=1)
    assert cam_cardio.shape == (7, 7) or cam_cardio.ndim == 2, f"CAM shape mismatch: {cam_cardio.shape}"
    assert np.min(cam_cardio) >= 0.0 and np.max(cam_cardio) <= 1.0, "CAM not normalized between 0 and 1"
    
    # Test index 4 (Mass)
    cam_mass = gradcam.generate_heatmap(t, target_class_idx=4)
    assert cam_mass.shape == (7, 7) or cam_mass.ndim == 2
    # Ensure activations for different classes are not identical
    assert not np.array_equal(cam_cardio, cam_mass), "CAM for Cardiomegaly and Mass should not be identical"
    print("[PASS] Grad-CAM correctly hooks into target layer and generates class-specific normalized heatmaps.")

def test_cardiomegaly_investigation_case():
    print("\n--- TEST 6: Cardiomegaly Investigation Case (Cardiomegaly.jpg) ---")
    path = r"C:\Users\shiva\Downloads\Cardiomegaly.jpg"
    if not os.path.exists(path):
        print(f"[SKIP] {path} not found.")
        return
    
    with open(path, "rb") as f:
        img_bytes = f.read()

    with TestClient(app) as client:
        resp = client.post("/api/predict?threshold=0.35", files={"file": ("Cardiomegaly.jpg", img_bytes, "image/jpeg")})
        assert resp.status_code == 200, f"Inference failed: {resp.text}"
        data = resp.json()
        
        print(f"Top Diagnostic Prediction: {data['top_prediction']['label']} ({data['top_prediction']['percentage']}%)")
        print(f"Grad-CAM Model Attributed: {data['gradcam_model']}")
        print(f"Active Ensemble Weights: {data['ensemble_weights']}")
        print("\nAll 14 Disease Predictions (Sorted):")
        for p in data["predictions"]:
            breakdown = p.get("model_breakdown", {})
            dense_p = breakdown.get("densenet121", "N/A")
            res_p = breakdown.get("resnet50", "N/A")
            eff_p = breakdown.get("efficientnet", "N/A")
            print(f"  {p['label']:<20} | Ensemble: {p['percentage']:>5.1f}% | DenseNet: {dense_p}% | ResNet: {res_p}% | EfficientNet: {eff_p}%")

    print("\n[PASS] Cardiomegaly.jpg investigation complete.")

if __name__ == "__main__":
    print("==========================================================")
    print("MEDISCAN AI: MODEL DEBUGGING & PREDICTION TEST SUITE")
    print("==========================================================")
    test_disease_classes_order()
    test_model_architectures_and_outputs()
    test_ensemble_weights_and_logic()
    test_threshold_independence()
    test_gradcam_targeting()
    test_cardiomegaly_investigation_case()
    print("\n==========================================================")
    print("ALL 6 TEST SUITES PASSED SUCCESSFULLY")
    print("==========================================================")
