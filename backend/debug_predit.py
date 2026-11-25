# debug_predict.py
import torch
from PIL import Image
# CHANGE THESE to match your project:
from model import densenet, resnet, effnet, LABELS, preprocess

IMAGES = ["Cardiomegaly.jpg", "normal.jpg", "Pneumonia.jpg", "Pleural Effusion.jpg"]

for name, m in [("DenseNet", densenet), ("ResNet", resnet), ("EfficientNet", effnet)]:
    m.eval()
    for path in IMAGES:
        img = Image.open(path).convert("RGB")
        x = preprocess(img).unsqueeze(0)
        with torch.no_grad():
            probs = torch.sigmoid(m(x))[0]
        top = sorted(zip(LABELS, probs.tolist()), key=lambda t: -t[1])[:5]
        print(f"\n{name} | {path}")
        print(f"  min={probs.min():.3f} max={probs.max():.3f}")
        for label, p in top:
            print(f"  {label:20s} {p:.3f}")