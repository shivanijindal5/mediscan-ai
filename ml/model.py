import os
import torch
import torch.nn as nn
from torchvision import models

class MediScanDenseNet121(nn.Module):
    def __init__(self, num_classes=14, pretrained=True):
        super(MediScanDenseNet121, self).__init__()
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        self.densenet = models.densenet121(weights=weights)
        in_features = self.densenet.classifier.in_features
        self.densenet.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.densenet(x)

    def get_probabilities(self, x):
        logits = self.forward(x)
        return torch.sigmoid(logits)

# Backward-compatible alias
MediScanDenseNet = MediScanDenseNet121

class MediScanResNet50(nn.Module):
    def __init__(self, num_classes=14, pretrained=True):
        super(MediScanResNet50, self).__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        self.resnet = models.resnet50(weights=weights)
        in_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.resnet(x)

    def get_probabilities(self, x):
        logits = self.forward(x)
        return torch.sigmoid(logits)

class MediScanEfficientNet(nn.Module):
    def __init__(self, num_classes=14, pretrained=True):
        super(MediScanEfficientNet, self).__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.efficientnet = models.efficientnet_b0(weights=weights)
        in_features = self.efficientnet.classifier[1].in_features
        self.efficientnet.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.efficientnet(x)

    def get_probabilities(self, x):
        logits = self.forward(x)
        return torch.sigmoid(logits)

def load_checkpoint_strictly(model, checkpoint_path, device='cpu'):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    
    # Strip unexpected module/data wrappers if present
    cleaned_state_dict = {}
    for k, v in state_dict.items():
        clean_k = k.replace('module.', '')
        cleaned_state_dict[clean_k] = v
        
    incompatible = model.load_state_dict(cleaned_state_dict, strict=False)
    if len(incompatible.missing_keys) > 0:
        print(f"[Warning] Missing keys when loading {checkpoint_path}: {incompatible.missing_keys[:5]}")
    if len(incompatible.unexpected_keys) > 0:
        print(f"[Warning] Unexpected keys in {checkpoint_path}: {incompatible.unexpected_keys[:5]}")
        
    return checkpoint

def build_model(arch="densenet121", num_classes=14, pretrained=True, checkpoint_path=None, device='cpu'):
    arch_lower = arch.lower()
    if arch_lower in ["densenet121", "densenet"]:
        model = MediScanDenseNet121(num_classes=num_classes, pretrained=pretrained)
    elif arch_lower in ["resnet50", "resnet"]:
        model = MediScanResNet50(num_classes=num_classes, pretrained=pretrained)
    elif arch_lower in ["efficientnet", "efficientnet_b0"]:
        model = MediScanEfficientNet(num_classes=num_classes, pretrained=pretrained)
    else:
        raise ValueError(f"Unsupported model architecture: {arch}. Choose densenet121, resnet50, or efficientnet.")

    if checkpoint_path:
        load_checkpoint_strictly(model, checkpoint_path, device=device)
    
    model.eval()
    model.to(device)
    return model

