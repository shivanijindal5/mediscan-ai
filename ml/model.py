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


def _norm_class(name):
    return str(name).strip().replace(' ', '_').lower()


def build_class_index_map(checkpoint_classes, target_classes):
    """Return index list mapping target_classes[i] -> checkpoint_classes[idx]."""
    ckpt_lookup = {_norm_class(c): idx for idx, c in enumerate(checkpoint_classes)}
    indices = []
    for target in target_classes:
        key = _norm_class(target)
        if key not in ckpt_lookup:
            raise ValueError(f"Target class '{target}' not found in checkpoint classes: {checkpoint_classes}")
        indices.append(ckpt_lookup[key])
    return indices


def load_checkpoint_strictly(
    model,
    checkpoint_path,
    device='cpu',
    expected_classes=None,
    allow_class_reorder=False,
):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid checkpoint format in {checkpoint_path}: expected dict, got {type(checkpoint)}")

    state_dict = checkpoint.get('model_state_dict', checkpoint)

    # Strip unexpected module. wrappers if present from DataParallel
    cleaned_state_dict = {}
    for k, v in state_dict.items():
        clean_k = k[7:] if k.startswith('module.') else k
        cleaned_state_dict[clean_k] = v

    # Strict load: fail loudly on any missing or unexpected keys
    model.load_state_dict(cleaned_state_dict, strict=True)

    if expected_classes is not None:
        ckpt_classes = checkpoint.get('classes')
        if ckpt_classes is None:
            raise ValueError(
                f"Checkpoint {checkpoint_path} is missing 'classes' metadata; "
                f"cannot verify output label mapping."
            )
        norm_ckpt = [_norm_class(c) for c in ckpt_classes]
        norm_exp = [_norm_class(c) for c in expected_classes]

        if set(norm_ckpt) != set(norm_exp) or len(norm_ckpt) != len(norm_exp):
            raise ValueError(
                f"Checkpoint class set mismatch!\n"
                f"  Checkpoint classes: {ckpt_classes}\n"
                f"  Expected classes:   {expected_classes}"
            )
        if norm_ckpt != norm_exp and not allow_class_reorder:
            raise ValueError(
                f"Checkpoint class order mismatch!\n"
                f"  Checkpoint order: {ckpt_classes}\n"
                f"  Expected order:   {expected_classes}"
            )

    return checkpoint


def build_model(
    arch="densenet121",
    num_classes=14,
    pretrained=True,
    checkpoint_path=None,
    device='cpu',
    expected_classes=None,
    allow_class_reorder=False,
):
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
        ckpt = load_checkpoint_strictly(
            model,
            checkpoint_path,
            device=device,
            expected_classes=expected_classes,
            allow_class_reorder=allow_class_reorder,
        )
        model.checkpoint_classes = ckpt.get('classes')

    model.eval()
    model.to(device)
    return model
