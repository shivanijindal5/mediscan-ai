import os
import torch
import numpy as np
import torchvision
import torchxrayvision as xrv

# The official 14 NIH ChestX-ray14 pathologies
TARGET_PATHOLOGIES = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass',
    'Nodule', 'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema',
    'Emphysema', 'Fibrosis', 'Pleural_Thickening', 'Hernia'
]

class ModelEnsemble:
    def __init__(self, device="cpu"):
        self.device = device
        self.classes = TARGET_PATHOLOGIES
        
        # Real clinically trained ensemble: 60% DenseNet-121 (NIH) + 40% ResNet-50 (Clinical Multi-dataset)
        # EfficientNet-B0 has no verified clinical weights and is excluded (weight 0.0)
        self.weights = {
            "densenet121": 0.6,
            "resnet50": 0.4,
            "efficientnet": 0.0
        }
        
        self.models = {}
        self.status = {}
        self.transforms = {}
        self.last_missing_notes = []
        self._initialize_models()

    def _initialize_models(self):
        # 1. DenseNet-121 (Trained on NIH ChestX-ray14)
        try:
            print(f"[Ensemble] Loading TorchXRayVision DenseNet-121 on {self.device}...")
            dense_model = xrv.models.DenseNet(weights="densenet121-res224-nih")
            dense_model.eval()
            dense_model.to(self.device)
            self.models["densenet121"] = dense_model
            self.status["densenet121"] = {
                "loaded": True,
                "type": "clinical_pretrained",
                "dataset": "NIH ChestX-ray14",
                "resolution": 224,
                "active_weight": self.weights["densenet121"]
            }
            self.transforms["densenet121"] = torchvision.transforms.Compose([
                xrv.datasets.XRayCenterCrop(),
                xrv.datasets.XRayResizer(224)
            ])
            print("[Ensemble] DenseNet-121 ready.")
        except Exception as e:
            print(f"[Ensemble] Error loading DenseNet-121: {e}")
            self.models["densenet121"] = None
            self.status["densenet121"] = {"loaded": False, "error": str(e)}

        # 2. ResNet-50 (Trained on multi-dataset Chest Radiographs at 512x512)
        try:
            print(f"[Ensemble] Loading TorchXRayVision ResNet-50 on {self.device}...")
            resnet_model = xrv.models.ResNet(weights="resnet50-res512-all")
            resnet_model.eval()
            resnet_model.to(self.device)
            self.models["resnet50"] = resnet_model
            self.status["resnet50"] = {
                "loaded": True,
                "type": "clinical_pretrained",
                "dataset": "Multi-dataset (PC, NIH, RSNA, SIIM, Vin)",
                "resolution": 512,
                "active_weight": self.weights["resnet50"]
            }
            self.transforms["resnet50"] = torchvision.transforms.Compose([
                xrv.datasets.XRayCenterCrop(),
                xrv.datasets.XRayResizer(512)
            ])
            print("[Ensemble] ResNet-50 ready.")
        except Exception as e:
            print(f"[Ensemble] Error loading ResNet-50: {e}")
            self.models["resnet50"] = None
            self.status["resnet50"] = {"loaded": False, "error": str(e)}

        # 3. EfficientNet-B0 (Documented honestly as disabled due to lack of trained weights)
        self.models["efficientnet"] = None
        self.status["efficientnet"] = {
            "loaded": False,
            "type": "disabled_untrained",
            "active_weight": 0.0,
            "notice": "Excluded from ensemble: No verified ChestX-ray14 trained weights exist."
        }

    def preprocess_image(self, img_np):
        """
        Applies exact TorchXRayVision preprocessing:
        1. Normalizes intensity from [0, 255] to [-1024, 1024]
        2. Converts multi-channel RGB to 2D grayscale
        3. Shapes to (1, H, W)
        """
        img = xrv.datasets.normalize(img_np, 255)
        if len(img.shape) > 2:
            img = img.mean(2)  # Convert RGB to single-channel 2D grayscale
        img = img[None, ...]  # Shape (1, H, W)
        return img

    def prepare_tensors(self, img_np):
        """
        Returns preprocessed tensors moved to target device (CUDA/CPU).
        """
        base_img = self.preprocess_image(img_np)
        
        t_img_dense = self.transforms["densenet121"](base_img)
        dense_tensor = torch.from_numpy(t_img_dense).unsqueeze(0).to(self.device)
        
        t_img_res = self.transforms["resnet50"](base_img)
        res_tensor = torch.from_numpy(t_img_res).unsqueeze(0).to(self.device)
        
        return dense_tensor, res_tensor

    def predict(self, img_np):
        """
        Executes multi-scale inference:
        - DenseNet-121 at 224x224
        - ResNet-50 at 512x512
        Combines probabilities by matching pathology names dynamically.
        """
        dense_tensor, res_tensor = self.prepare_tensors(img_np)
        
        raw_outputs = {}
        dense_model = self.models.get("densenet121")
        if dense_model is not None:
            with torch.no_grad():
                dense_out = dense_model(dense_tensor)[0].cpu().numpy()
            dense_map = {dense_model.pathologies[i]: float(dense_out[i]) for i in range(len(dense_model.pathologies))}
            raw_outputs["densenet121"] = dense_map

        res_model = self.models.get("resnet50")
        if res_model is not None:
            with torch.no_grad():
                res_out = res_model(res_tensor)[0].cpu().numpy()
            res_map = {res_model.pathologies[i]: float(res_out[i]) for i in range(len(res_model.pathologies))}
            raw_outputs["resnet50"] = res_map

        ensemble_probs, individual_probs = self.aggregate_outputs(raw_outputs)
        return ensemble_probs, individual_probs, dense_tensor

    def aggregate_outputs(self, raw_outputs):
        individual_probs = {}
        for arch in ["densenet121", "resnet50", "efficientnet"]:
            individual_probs[arch] = np.zeros(len(self.classes), dtype=np.float32)

        ensemble_probs = np.zeros(len(self.classes), dtype=np.float32)
        self.last_missing_notes = []

        for idx, target_name in enumerate(self.classes):
            norm_target = target_name.replace(" ", "_").lower()

            # 1. DenseNet lookup
            d_val = None
            if "densenet121" in raw_outputs:
                for p_name, val in raw_outputs["densenet121"].items():
                    if p_name.replace(" ", "_").lower() == norm_target:
                        d_val = max(0.0, min(1.0, val))
                        break

            # 2. ResNet lookup (do NOT silently copy DenseNet if missing)
            r_val = None
            if "resnet50" in raw_outputs:
                for p_name, val in raw_outputs["resnet50"].items():
                    if p_name.replace(" ", "_").lower() == norm_target:
                        r_val = max(0.0, min(1.0, val))
                        break

            individual_probs["densenet121"][idx] = d_val if d_val is not None else 0.0
            individual_probs["resnet50"][idx] = r_val if r_val is not None else 0.0
            individual_probs["efficientnet"][idx] = 0.0

            weighted_sum = 0.0
            active_weight = 0.0
            if d_val is not None:
                weighted_sum += self.weights["densenet121"] * d_val
                active_weight += self.weights["densenet121"]
            elif "densenet121" in raw_outputs:
                self.last_missing_notes.append(f"{target_name}: missing in densenet121")

            if r_val is not None:
                weighted_sum += self.weights["resnet50"] * r_val
                active_weight += self.weights["resnet50"]
            elif "resnet50" in raw_outputs:
                self.last_missing_notes.append(f"{target_name}: missing in resnet50")

            ensemble_probs[idx] = float(weighted_sum / active_weight) if active_weight > 0 else 0.0

        return ensemble_probs, individual_probs
