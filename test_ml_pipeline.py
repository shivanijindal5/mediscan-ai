import os
import shutil
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from ml.dataset import DISEASE_CLASSES
from ml.train import train
from ml.evaluate import evaluate_model
from ml.model import build_model
from ml.gradcam import GradCAM, overlay_cam, pil_to_base64

def main():
    print('=== 1. PREPARING TEST DATASET ===')
    test_data_dir = 'test_run_data'
    os.makedirs(os.path.join(test_data_dir, 'images'), exist_ok=True)

    records = []
    for i in range(20):
        img_name = f'xray_{i:04d}.png'
        arr = np.random.randint(40, 210, (224, 224), dtype=np.uint8)
        Image.fromarray(arr).convert('RGB').save(os.path.join(test_data_dir, 'images', img_name))
        
        findings = []
        if i % 3 == 0:
            findings.append('Cardiomegaly')
        if i % 4 == 0:
            findings.append('Effusion')
        if not findings:
            findings.append('No Finding')
        
        records.append({
            'Image Index': img_name,
            'Finding Labels': '|'.join(findings),
            'Patient ID': (i // 2) + 1
        })

    csv_path = os.path.join(test_data_dir, 'sample_metadata.csv')
    pd.DataFrame(records).to_csv(csv_path, index=False)
    print('Dataset created with 20 samples.')

    print('=== 2. RUNNING SANITY TRAINING RUN (1 EPOCH) ===')
    temp_models_dir = os.path.join(test_data_dir, 'models')
    checkpoint_path = train(csv_path, os.path.join(test_data_dir, 'images'), output_dir=temp_models_dir, epochs=1, batch_size=4)
    assert os.path.exists(checkpoint_path), 'Model checkpoint not saved!'
    print(f'Saved checkpoint at {checkpoint_path}')

    print('=== 3. RUNNING EVALUATION ===')
    eval_results = evaluate_model(csv_path, os.path.join(test_data_dir, 'images'), checkpoint_path, threshold=0.3)
    print('Mean AUC:', eval_results['mean_auc'])

    print('=== 4. TESTING INFERENCE & GRAD-CAM ===')
    device = 'cpu'
    model = build_model(num_classes=14, checkpoint_path=checkpoint_path, device=device)
    model.eval()

    test_img_path = os.path.join(test_data_dir, 'images', 'xray_0000.png')
    pil_img = Image.open(test_img_path).convert('RGB')

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(pil_img).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.sigmoid(logits).squeeze().cpu().numpy()

    top_idx = int(np.argmax(probs))
    top_class = DISEASE_CLASSES[top_idx]
    print(f'Top prediction: {top_class} ({probs[top_idx]:.4f})')

    gradcam = GradCAM(model)
    heatmap = gradcam.generate_heatmap(input_tensor, top_idx)
    overlay = overlay_cam(pil_img, heatmap)
    b64_str = pil_to_base64(overlay)
    assert b64_str.startswith('data:image/jpeg;base64,')
    print('Grad-CAM overlay generated successfully.')

    shutil.rmtree(test_data_dir)
    print('=== ALL ML PHASES (1-6) PASSED AND VERIFIED ===')

if __name__ == '__main__':
    main()
