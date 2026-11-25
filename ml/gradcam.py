import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.cm as cm
import io
import base64

class GradCAM:
    def __init__(self, model, target_layer=None, model_name=None):
        self.model = model
        self.model.eval()
        self.gradients = None
        self.activations = None
        
        # Identify target layer automatically
        if target_layer is not None:
            self.target_layer = target_layer
            self.model_name = model_name or "CustomModel"
        elif hasattr(model, 'features') and hasattr(model.features, 'denseblock4'):
            self.target_layer = model.features.denseblock4
            self.model_name = "DenseNet-121 (denseblock4)"
        elif hasattr(model, 'densenet') and hasattr(model.densenet, 'features'):
            self.target_layer = model.densenet.features.denseblock4
            self.model_name = "DenseNet-121 (denseblock4)"
        elif hasattr(model, 'resnet') and hasattr(model.resnet, 'layer4'):
            self.target_layer = model.resnet.layer4
            self.model_name = "ResNet-50 (layer4)"
        else:
            # Fallback search for denseblock4 or layer4
            found = False
            for name, module in model.named_modules():
                if "denseblock4" in name:
                    self.target_layer = module
                    self.model_name = f"DenseNet-121 ({name})"
                    found = True
                    break
                elif "layer4" in name:
                    self.target_layer = module
                    self.model_name = f"ResNet-50 ({name})"
                    found = True
                    break
            if not found:
                raise ValueError("Target layer could not be determined automatically for model.")

    def generate_heatmap(self, input_tensor, target_class_idx):
        """
        Generates Grad-CAM activation heatmap for the given target class index.
        """
        self.model.zero_grad()
        self.gradients = None
        self.activations = None

        def forward_hook(module, inp, out):
            self.activations = out
            out.register_hook(self._save_gradient)

        handle = self.target_layer.register_forward_hook(forward_hook)
        
        try:
            # Forward pass (ensure gradients tracked for backward)
            with torch.enable_grad():
                tensor_copy = input_tensor.clone().detach().requires_grad_(True)
                logits = self.model(tensor_copy)

                if isinstance(target_class_idx, str) and hasattr(self.model, "pathologies"):
                    # Lookup by pathology name
                    norm_target = target_class_idx.replace(" ", "_").lower()
                    matched_idx = None
                    for i, p in enumerate(self.model.pathologies):
                        if p.replace(" ", "_").lower() == norm_target:
                            matched_idx = i
                            break
                    target_idx = matched_idx if matched_idx is not None else 0
                else:
                    target_idx = int(target_class_idx)

                score = logits[0, target_idx]
                self.model.zero_grad()
                score.backward(retain_graph=False)

            if self.gradients is None or self.activations is None:
                return np.zeros((input_tensor.shape[2], input_tensor.shape[3]), dtype=np.float32)

            # Global average pooling of gradients
            weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
            cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
            cam = F.relu(cam)

            cam_np = cam.squeeze().detach().cpu().numpy()
            min_val = np.min(cam_np)
            max_val = np.max(cam_np)
            if max_val > min_val:
                cam_np = (cam_np - min_val) / (max_val - min_val)
            else:
                cam_np = np.zeros_like(cam_np)

            return cam_np
        finally:
            # Guarantee hook removal and reference clearing under all circumstances
            handle.remove()
            self.gradients = None
            self.activations = None
            self.model.zero_grad()

    def _save_gradient(self, grad):
        self.gradients = grad

def overlay_cam(pil_img, heatmap, alpha=0.45, colormap='jet'):
    w, h = pil_img.size
    heatmap_img = Image.fromarray((heatmap * 255).astype(np.uint8)).resize((w, h), resample=Image.BICUBIC)
    heatmap_arr = np.array(heatmap_img) / 255.0

    cmap = cm.get_cmap(colormap)
    colored_cam = cmap(heatmap_arr)[:, :, :3]
    colored_cam = (colored_cam * 255).astype(np.uint8)

    colored_cam_pil = Image.fromarray(colored_cam)
    blended = Image.blend(pil_img.convert('RGB'), colored_cam_pil, alpha=alpha)
    return blended

def pil_to_base64(pil_img, format='JPEG'):
    buffered = io.BytesIO()
    pil_img.save(buffered, format=format, quality=90)
    return 'data:image/jpeg;base64,' + base64.b64encode(buffered.getvalue()).decode('utf-8')
