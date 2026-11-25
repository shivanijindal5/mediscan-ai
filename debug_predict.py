import os
import sys
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from ml.dataset import DISEASE_CLASSES
from ml.ensemble import ModelEnsemble
from ml.model import build_model

def audit_models():
    print("=" * 80)
    print("1. AUDIT OF WEIGHTS LOADING, CHECKPOINTS & ARCHITECTURES")
    print("=" * 80)
    
    models_dir = os.path.join(ROOT_DIR, "models")
    ckpts = {
        "densenet121": "mediscan_densenet121.pth",
        "resnet50": "mediscan_resnet50.pth",
        "efficientnet": "mediscan_efficientnet.pth"
    }
    
    for arch, ckpt_name in ckpts.items():
        ckpt_path = os.path.join(models_dir, ckpt_name)
        exists = os.path.exists(ckpt_path)
        print(f"\n--- Architecture: {arch} ---")
        print(f"Checkpoint Path: {ckpt_path}")
        print(f"File Exists: {exists}")
        
        if exists:
            file_size = os.path.getsize(ckpt_path)
            print(f"File Size: {file_size / (1024*1024):.2f} MB")
            try:
                raw_ckpt = torch.load(ckpt_path, map_location='cpu')
                if isinstance(raw_ckpt, dict):
                    print("Checkpoint Keys:", list(raw_ckpt.keys()))
                    if 'epoch' in raw_ckpt:
                        print("Epoch:", raw_ckpt.get('epoch'))
                    if 'val_loss' in raw_ckpt:
                        print("Val Loss:", raw_ckpt.get('val_loss'))
                    if 'classes' in raw_ckpt:
                        print("Saved Classes:", raw_ckpt.get('classes'))
                    state_dict = raw_ckpt.get('model_state_dict', raw_ckpt)
                else:
                    state_dict = raw_ckpt
                
                # Check for module. prefix
                has_module_prefix = any(k.startswith('module.') for k in state_dict.keys())
                print(f"Has 'module.' prefix (DataParallel): {has_module_prefix}")
                
                # Test loading with strict=True and inspect keys
                model = build_model(arch=arch, num_classes=14, pretrained=False, device='cpu')
                cleaned_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
                incomp = model.load_state_dict(cleaned_state_dict, strict=False)
                print(f"Missing keys ({len(incomp.missing_keys)}): {incomp.missing_keys[:5]}")
                print(f"Unexpected keys ({len(incomp.unexpected_keys)}): {incomp.unexpected_keys[:5]}")
                
                # Inspect final linear layer weights
                if arch == "densenet121":
                    head_w = model.densenet.classifier.weight
                elif arch == "resnet50":
                    head_w = model.resnet.fc.weight
                elif arch == "efficientnet":
                    head_w = model.efficientnet.classifier[1].weight
                print(f"Head weight stats -> shape: {head_w.shape}, mean: {head_w.mean().item():.6f}, std: {head_w.std().item():.6f}, min: {head_w.min().item():.6f}, max: {head_w.max().item():.6f}")
            except Exception as e:
                print(f"Error loading checkpoint: {e}")
        else:
            print("Checkpoint does NOT exist on disk. Model initialized with ImageNet backbone + random 14-class head.")
            model = build_model(arch=arch, num_classes=14, pretrained=True, device='cpu')
            if arch == "densenet121":
                head_w = model.densenet.classifier.weight
            elif arch == "resnet50":
                head_w = model.resnet.fc.weight
            elif arch == "efficientnet":
                head_w = model.efficientnet.classifier[1].weight
            print(f"Head weight stats (Random init) -> shape: {head_w.shape}, mean: {head_w.mean().item():.6f}, std: {head_w.std().item():.6f}")

def run_predictions_audit():
    print("\n" + "=" * 80)
    print("2. SANITY PREDICTION TESTS ON TEST IMAGES (INDIVIDUAL & ENSEMBLE)")
    print("=" * 80)
    
    ensemble = ModelEnsemble(models_dir=os.path.join(ROOT_DIR, "models"), device="cpu")
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_files = [
        ("Cardiomegaly.jpg", r"C:\Users\shiva\Downloads\Cardiomegaly.jpg"),
        ("normal.jpg", r"C:\Users\shiva\Downloads\normal.jpg"),
        ("Pleural Effusion.jpg", r"C:\Users\shiva\Downloads\Pleural Effusion.jpg"),
        ("Pneumonia.jpg", r"C:\Users\shiva\Downloads\Pneumonia.jpg"),
        ("normal2.jpg", r"C:\Users\shiva\Downloads\normal2.jpg")
    ]
    
    for label, fpath in test_files:
        if not os.path.exists(fpath):
            print(f"\nSkipping {label} (not found at {fpath})")
            continue
            
        print(f"\n>>>>>>>>>>>> TEST IMAGE: {label} <<<<<<<<<<<<")
        pil_img = Image.open(fpath).convert("RGB")
        print(f"Image original size: {pil_img.size}, mode: {pil_img.mode}")
        tensor = transform(pil_img).unsqueeze(0)
        
        # 1. Individual models
        with torch.no_grad():
            for arch in ["densenet121", "resnet50", "efficientnet"]:
                m = ensemble.models.get(arch)
                m.eval()
                logits = m(tensor)
                probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
                sorted_idx = np.argsort(probs)[::-1]
                print(f"\n[{arch.upper()}] Status: {ensemble.status[arch]['type']}")
                print(f"  Min prob: {probs.min()*100:.2f}%, Max prob: {probs.max()*100:.2f}%, Spread (Max-Min): {(probs.max()-probs.min())*100:.2f}%")
                print("  Top 5 Predictions:")
                for rank, idx in enumerate(sorted_idx[:5], 1):
                    print(f"    {rank}. {DISEASE_CLASSES[idx]:<20} {probs[idx]*100:.2f}% (logit: {logits[0, idx].item():.4f})")
                print("  Bottom 3 Predictions:")
                for rank, idx in enumerate(sorted_idx[-3:], 1):
                    print(f"    {rank}. {DISEASE_CLASSES[idx]:<20} {probs[idx]*100:.2f}% (logit: {logits[0, idx].item():.4f})")
        
        # 2. Ensemble
        ens_probs, _ = ensemble.predict(tensor)
        ens_sorted_idx = np.argsort(ens_probs)[::-1]
        print(f"\n[ENSEMBLE (0.4 DenseNet + 0.3 ResNet + 0.3 EfficientNet)]")
        print(f"  Min: {ens_probs.min()*100:.2f}%, Max: {ens_probs.max()*100:.2f}%, Spread: {(ens_probs.max()-ens_probs.min())*100:.2f}%")
        print("  Full 14-Class Output:")
        for rank, idx in enumerate(ens_sorted_idx, 1):
            print(f"    {rank:2d}. {DISEASE_CLASSES[idx]:<20} {ens_probs[idx]*100:.2f}%")

if __name__ == "__main__":
    audit_models()
    run_predictions_audit()
