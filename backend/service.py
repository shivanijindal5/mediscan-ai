import os
import sys
import io
import time
import torch
import psutil
import numpy as np
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ml.ensemble import ModelEnsemble, TARGET_PATHOLOGIES
from ml.gradcam import GradCAM, overlay_cam, pil_to_base64

DISCLAIMER_TEXT = "FOR EDUCATIONAL AND RESEARCH PURPOSES ONLY. NOT FOR DIAGNOSIS OR CLINICAL DECISION MAKING."

def get_process_rss_mb():
    try:
        return psutil.Process().memory_info().rss / (1024 * 1024)
    except Exception:
        return 0.0

def sync_cuda_if_needed():
    if torch.cuda.is_available():
        torch.cuda.synchronize()

class ModelService:
    def __init__(self):
        # Choose CUDA if available, else CPU
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.classes = TARGET_PATHOLOGIES
        
        print(f"[ModelService] Initializing models once at startup on device: {self.device}")
        if self.device == "cuda":
            print(f"[ModelService] GPU: {torch.cuda.get_device_name(0)}")
            torch.cuda.reset_peak_memory_stats()
            
        self.ensemble = ModelEnsemble(device=self.device)
        
        # Primary Grad-CAM model is DenseNet-121
        primary_model = self.ensemble.models.get("densenet121")
        if primary_model is not None:
            self.gradcam = GradCAM(primary_model)
        else:
            self.gradcam = None

    def predict(self, image_bytes, threshold=0.50, target_class=None):
        sync_cuda_if_needed()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            
        rss_before = get_process_rss_mb()
        request_t0 = time.time()
        
        # Stage 1: Decode image bytes
        t0 = time.time()
        try:
            pil_img = Image.open(io.BytesIO(image_bytes))
            img_np = np.array(pil_img.convert("RGB"))
        except Exception:
            raise ValueError("Invalid image file. Could not decode image.")
        stage1_decode_ms = round((time.time() - t0) * 1000, 2)

        # Stage 2: Preprocessing (normalize, grayscale, crop & multi-scale resize)
        t0 = time.time()
        dense_tensor, res_tensor = self.ensemble.prepare_tensors(img_np)
        sync_cuda_if_needed()
        stage2_preprocess_ms = round((time.time() - t0) * 1000, 2)

        # Stage 3: DenseNet-121 Forward Pass
        t0 = time.time()
        raw_outputs = {}
        dense_model = self.ensemble.models.get("densenet121")
        if dense_model is not None:
            with torch.no_grad():
                dense_out = dense_model(dense_tensor)[0].cpu().numpy()
            dense_map = {dense_model.pathologies[i]: float(dense_out[i]) for i in range(len(dense_model.pathologies))}
            raw_outputs["densenet121"] = dense_map
        sync_cuda_if_needed()
        stage3_densenet_ms = round((time.time() - t0) * 1000, 2)

        # Stage 4: ResNet-50 Forward Pass
        t0 = time.time()
        res_model = self.ensemble.models.get("resnet50")
        if res_model is not None:
            with torch.no_grad():
                res_out = res_model(res_tensor)[0].cpu().numpy()
            res_map = {res_model.pathologies[i]: float(res_out[i]) for i in range(len(res_model.pathologies))}
            raw_outputs["resnet50"] = res_map
        sync_cuda_if_needed()
        stage4_resnet_ms = round((time.time() - t0) * 1000, 2)

        # Stage 5: Pathology Mapping & Aggregation
        t0 = time.time()
        ensemble_probs, individual_probs = self.ensemble.aggregate_outputs(raw_outputs)
        
        predictions = []
        for idx, cls_name in enumerate(self.classes):
            p = float(ensemble_probs[idx])
            
            if p >= 0.70:
                risk = "High"
            elif p >= threshold:
                risk = "Moderate"
            else:
                risk = "Low"
                
            model_breakdown = {}
            for arch, probs_array in individual_probs.items():
                model_breakdown[arch] = round(float(probs_array[idx]) * 100, 1)

            predictions.append({
                "label": cls_name.replace("_", " "),
                "raw_label": cls_name,
                "confidence": round(p, 4),
                "percentage": round(p * 100, 1),
                "risk_level": risk,
                "is_detected": bool(p >= threshold),
                "model_breakdown": model_breakdown
            })

        predictions.sort(key=lambda x: x["confidence"], reverse=True)
        detected = [p for p in predictions if p["is_detected"]]
        has_findings = len(detected) > 0
        highest_pathology_pred = predictions[0]

        if has_findings:
            top_pred = detected[0]
            top_pred_display = {
                "label": top_pred["label"],
                "raw_label": top_pred["raw_label"],
                "confidence": top_pred["confidence"],
                "percentage": top_pred["percentage"],
                "risk_level": top_pred["risk_level"],
                "is_detected": True,
                "highest_pathology": f"{top_pred['label']} ({top_pred['percentage']}%)",
                "model_breakdown": top_pred["model_breakdown"]
            }
            gradcam_target = target_class or top_pred["raw_label"]
        else:
            top_pred_display = {
                "label": "No findings above threshold",
                "raw_label": "No_Finding",
                "confidence": highest_pathology_pred["confidence"],
                "percentage": highest_pathology_pred["percentage"],
                "risk_level": "Low",
                "is_detected": False,
                "highest_pathology": f"{highest_pathology_pred['label']} ({highest_pathology_pred['percentage']}%)",
                "model_breakdown": {arch: round(float(individual_probs[arch][self.classes.index(highest_pathology_pred['raw_label'])]) * 100, 1) for arch in individual_probs}
            }
            gradcam_target = target_class or highest_pathology_pred["raw_label"]
        stage5_ensemble_struct_ms = round((time.time() - t0) * 1000, 2)

        # Stage 6: Grad-CAM Saliency Backprop
        t0 = time.time()
        heatmap = None
        gradcam_model_name = "None"
        if self.gradcam is not None and dense_tensor is not None:
            try:
                heatmap = self.gradcam.generate_heatmap(dense_tensor, gradcam_target)
                gradcam_model_name = self.gradcam.model_name
            except Exception as e:
                print(f"[Warning] Grad-CAM generation error: {e}")
        sync_cuda_if_needed()
        stage6_gradcam_backprop_ms = round((time.time() - t0) * 1000, 2)

        # Stage 7: Heatmap Overlay & Base64 JPEG Encoding
        t0 = time.time()
        gradcam_b64 = None
        if heatmap is not None:
            try:
                overlay_img = overlay_cam(pil_img, heatmap, alpha=0.45)
                gradcam_b64 = pil_to_base64(overlay_img)
            except Exception as e:
                print(f"[Warning] Grad-CAM overlay error: {e}")
        stage7_overlay_encode_ms = round((time.time() - t0) * 1000, 2)

        total_elapsed_ms = round((time.time() - request_t0) * 1000, 2)
        rss_after = get_process_rss_mb()
        rss_delta = round(rss_after - rss_before, 2)
        
        gpu_mem_max_mb = 0.0
        if torch.cuda.is_available():
            gpu_mem_max_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

        print(
            f"[Inference Log] Total: {total_elapsed_ms}ms | "
            f"Decode: {stage1_decode_ms}ms | Preprocess: {stage2_preprocess_ms}ms | "
            f"DenseNet: {stage3_densenet_ms}ms | ResNet: {stage4_resnet_ms}ms | "
            f"Ensemble: {stage5_ensemble_struct_ms}ms | GradCAM: {stage6_gradcam_backprop_ms}ms | "
            f"Overlay/Encode: {stage7_overlay_encode_ms}ms | "
            f"RSS: {rss_before:.1f}MB -> {rss_after:.1f}MB (Delta: {rss_delta:+.1f}MB) | "
            f"GPU Peak: {gpu_mem_max_mb:.1f}MB"
        )

        return {
            "top_prediction": top_pred_display,
            "has_findings": has_findings,
            "threshold_used": threshold,
            "threshold_type": "clinical_calibrated_cutoff",
            "explained_finding": gradcam_target.replace("_", " "),
            "gradcam_image": gradcam_b64,
            "gradcam_model": gradcam_model_name,
            "predictions": predictions,
            "ensemble_weights": self.ensemble.weights,
            "model_status": self.ensemble.status,
            "disclaimer": DISCLAIMER_TEXT,
            "inference_time_ms": total_elapsed_ms,
            "device_used": self.device,
            "timing_breakdown_ms": {
                "stage1_decode": stage1_decode_ms,
                "stage2_preprocess": stage2_preprocess_ms,
                "stage3_densenet": stage3_densenet_ms,
                "stage4_resnet": stage4_resnet_ms,
                "stage5_ensemble_struct": stage5_ensemble_struct_ms,
                "stage6_gradcam_backprop": stage6_gradcam_backprop_ms,
                "stage7_overlay_encode": stage7_overlay_encode_ms,
                "total": total_elapsed_ms
            },
            "memory_usage": {
                "rss_before_mb": round(rss_before, 2),
                "rss_after_mb": round(rss_after, 2),
                "rss_delta_mb": rss_delta,
                "gpu_max_allocated_mb": gpu_mem_max_mb
            }
        }
