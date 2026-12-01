import os
import sys
import io
import json
import time
import torch
import psutil
import numpy as np
import torchxrayvision as xrv
from PIL import Image

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ml.ensemble import ModelEnsemble, TARGET_PATHOLOGIES
from ml.gradcam import GradCAM, overlay_cam, pil_to_base64

DISCLAIMER_TEXT = "FOR EDUCATIONAL AND RESEARCH PURPOSES ONLY. NOT FOR DIAGNOSIS OR CLINICAL DECISION MAKING."
THRESHOLDS_PATH = os.path.join(ROOT_DIR, "models", "thresholds.json")

# Input-quality & OOD thresholds calibrated from 500 NIH validation images
# (AE_MSE_WARN = p95: 6491.98, AE_MSE_REJECT = p99: 8525.68; NIH val min intensity_std = 29.67)
MIN_IMAGE_DIM = 128
MAX_ASPECT_RATIO = 2.5
MAX_RGB_CHANNEL_DIFF = 10.0
MIN_INTENSITY_STD = 15.0
AE_MSE_WARN = 6492.0
AE_MSE_REJECT = 8526.0
LOW_CONFIDENCE_CEILING = 0.40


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
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(os.cpu_count() or 1)
        self.classes = TARGET_PATHOLOGIES

        print(f"[ModelService] Initializing models once at startup on device: {self.device}")
        if self.device == "cuda":
            print(f"[ModelService] GPU: {torch.cuda.get_device_name(0)}")
            torch.cuda.reset_peak_memory_stats()

        self.ensemble = ModelEnsemble(device=self.device)

        # Primary Grad-CAM model is DenseNet-121
        primary_model = self.ensemble.models.get("densenet121")
        self.gradcam = GradCAM(primary_model) if primary_model is not None else None

        # Optional TorchXRayVision Autoencoder for OOD detection
        self.ae_model = None
        try:
            ae = xrv.autoencoders.ResNetAE(weights="101-elastic")
            ae.eval()
            ae.to(self.device)
            self.ae_model = ae
            print("[ModelService] ResNetAE (101-elastic) OOD detector ready.")
        except Exception as e:
            print(f"[ModelService] ResNetAE OOD detector unavailable ({e}); using heuristics only.")

        # Load per-class validation-tuned thresholds if present
        self.per_class_thresholds = {}
        self.thresholds_meta = {}
        self._load_thresholds()

    def _load_thresholds(self):
        if os.path.isfile(THRESHOLDS_PATH):
            try:
                with open(THRESHOLDS_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.per_class_thresholds = data.get("thresholds", {})
                self.thresholds_meta = {k: v for k, v in data.items() if k != "thresholds"}
                print(f"[ModelService] Loaded per-class thresholds from {THRESHOLDS_PATH}")
            except Exception as e:
                print(f"[ModelService] Failed to load {THRESHOLDS_PATH}: {e}")

    def assess_input_quality(self, pil_img, img_np, dense_tensor):
        width, height = pil_img.size
        min_dim = min(width, height)
        aspect_ratio = max(width / max(height, 1), height / max(width, 1))

        r = img_np[:, :, 0].astype(np.float32)
        g = img_np[:, :, 1].astype(np.float32)
        b = img_np[:, :, 2].astype(np.float32)
        rgb_diff = float((np.abs(r - g).mean() + np.abs(g - b).mean()) / 2.0)

        gray = img_np.mean(axis=2).astype(np.float32)
        intensity_mean = float(gray.mean())
        intensity_std = float(gray.std())

        reasons = []
        warnings = []

        if min_dim < MIN_IMAGE_DIM:
            reasons.append(f"Image resolution ({width}x{height}) is too small (minimum {MIN_IMAGE_DIM}px).")
        if aspect_ratio > MAX_ASPECT_RATIO:
            reasons.append(f"Aspect ratio ({aspect_ratio:.2f}) is too extreme for a chest radiograph.")
        if rgb_diff > MAX_RGB_CHANNEL_DIFF:
            reasons.append(
                f"Image is not grayscale (mean channel difference {rgb_diff:.1f} > {MAX_RGB_CHANNEL_DIFF})."
            )
        if intensity_std < MIN_INTENSITY_STD:
            reasons.append(
                f"Image lacks contrast / appears flat or blank (intensity std {intensity_std:.1f} < {MIN_INTENSITY_STD})."
            )
        elif intensity_mean < 12.0 or intensity_mean > 243.0:
            warnings.append(f"Unusual overall exposure (mean intensity {intensity_mean:.1f}/255).")

        ae_mse = None
        if self.ae_model is not None and dense_tensor is not None:
            with torch.no_grad():
                out = self.ae_model(dense_tensor)
                recon = out["out"] if isinstance(out, dict) else out
                ae_mse = float(torch.mean((dense_tensor - recon) ** 2).item())
            if ae_mse > AE_MSE_REJECT:
                reasons.append(
                    f"Out-of-distribution image detected by chest X-ray autoencoder (MSE {ae_mse:.0f} > {AE_MSE_REJECT:.0f})."
                )
            elif ae_mse > AE_MSE_WARN:
                warnings.append(
                    f"Borderline autoencoder reconstruction error (MSE {ae_mse:.0f}); image may not be a standard chest X-ray."
                )

        accepted = len(reasons) == 0
        status = "rejected" if not accepted else ("warning" if warnings else "ok")

        return {
            "status": status,
            "accepted": accepted,
            "reasons": reasons,
            "warnings": warnings,
            "metrics": {
                "width": int(width),
                "height": int(height),
                "aspect_ratio": round(aspect_ratio, 2),
                "rgb_channel_diff": round(rgb_diff, 2),
                "intensity_mean": round(intensity_mean, 2),
                "intensity_std": round(intensity_std, 2),
                "ae_available": self.ae_model is not None,
                "ae_mse": round(ae_mse, 1) if ae_mse is not None else None,
            },
            "limitations": (
                "Simple heuristics and autoencoder OOD checks cannot reliably reject "
                "other-body-part X-rays (e.g., hand, knee) or CT slices."
            ),
        }

    def _build_model_info(self):
        return {
            "ensemble": "60% TorchXRayVision DenseNet-121 (densenet121-res224-nih) + 40% TorchXRayVision ResNet-50 (resnet50-res512-all)",
            "training_data": (
                "densenet121-res224-nih trained on NIH ChestX-ray14; "
                "resnet50-res512-all trained on multi-center CXR datasets (NIH, PadChest, RSNA, SIIM, VinDr)."
            ),
            "local_checkpoint_used": False,
            "op_norm_applied_by_xrv": True,
            "missing_pathology_notes": self.ensemble.last_missing_notes,
        }

    def predict(self, image_bytes, threshold=None, target_class=None):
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

        # Input quality + OOD gate BEFORE reporting disease findings
        input_quality = self.assess_input_quality(pil_img, img_np, dense_tensor)
        if not input_quality["accepted"]:
            total_elapsed_ms = round((time.time() - request_t0) * 1000, 2)
            rss_after = get_process_rss_mb()
            gpu_mem_max_mb = (
                round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
                if torch.cuda.is_available()
                else 0.0
            )
            return {
                "top_prediction": {
                    "label": "Input rejected (low quality / non-chest image)",
                    "raw_label": "Rejected",
                    "confidence": 0.0,
                    "percentage": 0.0,
                    "risk_level": "N/A",
                    "is_detected": False,
                    "highest_pathology": None,
                    "model_breakdown": {},
                },
                "has_findings": False,
                "low_confidence": False,
                "threshold_used": threshold if threshold is not None else 0.50,
                "threshold_type": "not_applied_input_rejected",
                "input_quality": input_quality,
                "warnings": input_quality["reasons"],
                "explained_finding": None,
                "gradcam_image": None,
                "gradcam_model": "None",
                "predictions": [],
                "ensemble_weights": self.ensemble.weights,
                "model_status": self.ensemble.status,
                "model_info": self._build_model_info(),
                "disclaimer": DISCLAIMER_TEXT,
                "inference_time_ms": total_elapsed_ms,
                "device_used": self.device,
                "memory_usage": {
                    "rss_before_mb": round(rss_before, 2),
                    "rss_after_mb": round(rss_after, 2),
                    "rss_delta_mb": round(rss_after - rss_before, 2),
                    "gpu_max_allocated_mb": gpu_mem_max_mb,
                },
            }

        # Stage 3: DenseNet-121 Forward Pass
        t0 = time.time()
        raw_outputs = {}
        dense_model = self.ensemble.models.get("densenet121")
        if dense_model is not None:
            with torch.no_grad():
                dense_out = dense_model(dense_tensor)[0].cpu().numpy()
            raw_outputs["densenet121"] = {
                dense_model.pathologies[i]: float(dense_out[i])
                for i in range(len(dense_model.pathologies))
            }
        sync_cuda_if_needed()
        stage3_densenet_ms = round((time.time() - t0) * 1000, 2)

        # Stage 4: ResNet-50 Forward Pass
        t0 = time.time()
        res_model = self.ensemble.models.get("resnet50")
        if res_model is not None:
            with torch.no_grad():
                res_out = res_model(res_tensor)[0].cpu().numpy()
            raw_outputs["resnet50"] = {
                res_model.pathologies[i]: float(res_out[i])
                for i in range(len(res_model.pathologies))
            }
        sync_cuda_if_needed()
        stage4_resnet_ms = round((time.time() - t0) * 1000, 2)

        # Stage 5: Pathology Mapping, Thresholding & Low-Confidence Check
        t0 = time.time()
        ensemble_probs, individual_probs = self.ensemble.aggregate_outputs(raw_outputs)

        # Refresh thresholds if models/thresholds.json was created after init
        if not self.per_class_thresholds and os.path.isfile(THRESHOLDS_PATH):
            self._load_thresholds()

        if threshold is not None:
            threshold_type = "user_slider_override"
            effective_global_threshold = float(threshold)
        elif self.per_class_thresholds:
            threshold_type = "validation_f1_tuned_per_class"
            effective_global_threshold = 0.50
        else:
            threshold_type = "fixed_default_0.50"
            effective_global_threshold = 0.50

        predictions = []
        for idx, cls_name in enumerate(self.classes):
            p = float(ensemble_probs[idx])
            cls_thresh = (
                float(threshold)
                if threshold is not None
                else float(self.per_class_thresholds.get(cls_name, 0.50))
            )

            if p >= max(0.70, cls_thresh + 0.15):
                risk = "High"
            elif p >= cls_thresh:
                risk = "Moderate"
            else:
                risk = "Low"

            model_breakdown = {
                arch: round(float(probs_array[idx]) * 100, 1)
                for arch, probs_array in individual_probs.items()
            }

            predictions.append({
                "label": cls_name.replace("_", " "),
                "raw_label": cls_name,
                "confidence": round(p, 4),
                "percentage": round(p * 100, 1),
                "threshold_used": round(cls_thresh, 2),
                "risk_level": risk,
                "is_detected": bool(p >= cls_thresh),
                "model_breakdown": model_breakdown,
            })

        predictions.sort(key=lambda x: x["confidence"], reverse=True)
        detected = [p for p in predictions if p["is_detected"]]
        has_findings = len(detected) > 0
        highest_pathology_pred = predictions[0]
        low_confidence = (not has_findings) and (highest_pathology_pred["confidence"] < LOW_CONFIDENCE_CEILING)

        warnings = list(input_quality["warnings"])
        if low_confidence:
            warnings.append(
                f"Low confidence: all pathology scores are weak (highest: {highest_pathology_pred['label']} at {highest_pathology_pred['percentage']}%)."
            )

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
                "model_breakdown": top_pred["model_breakdown"],
            }
            gradcam_target = target_class or top_pred["raw_label"]
        else:
            label_text = (
                "No findings (all probabilities weak / low confidence)"
                if low_confidence
                else "No findings above threshold"
            )
            top_pred_display = {
                "label": label_text,
                "raw_label": "No_Finding",
                "confidence": highest_pathology_pred["confidence"],
                "percentage": highest_pathology_pred["percentage"],
                "risk_level": "Low",
                "is_detected": False,
                "highest_pathology": f"{highest_pathology_pred['label']} ({highest_pathology_pred['percentage']}%)",
                "model_breakdown": highest_pathology_pred["model_breakdown"],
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
        gpu_mem_max_mb = (
            round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
            if torch.cuda.is_available()
            else 0.0
        )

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
            "low_confidence": low_confidence,
            "threshold_used": effective_global_threshold,
            "threshold_type": threshold_type,
            "per_class_thresholds_active": bool(threshold is None and self.per_class_thresholds),
            "input_quality": input_quality,
            "warnings": warnings,
            "explained_finding": gradcam_target.replace("_", " "),
            "gradcam_image": gradcam_b64,
            "gradcam_model": gradcam_model_name,
            "predictions": predictions,
            "ensemble_weights": self.ensemble.weights,
            "model_status": self.ensemble.status,
            "model_info": self._build_model_info(),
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
                "total": total_elapsed_ms,
            },
            "memory_usage": {
                "rss_before_mb": round(rss_before, 2),
                "rss_after_mb": round(rss_after, 2),
                "rss_delta_mb": rss_delta,
                "gpu_max_allocated_mb": gpu_mem_max_mb,
            },
        }
