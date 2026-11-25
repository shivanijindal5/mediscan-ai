import os
import sys
import io
import zipfile
import torch
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from backend.service import ModelService

def test_five_images():
    print("=" * 80)
    print("PART 1: EVALUATION ON THE 5 USER TEST IMAGES")
    print("=" * 80)
    
    service = ModelService()
    test_files = [
        ("Cardiomegaly.jpg", r"C:\Users\shiva\Downloads\Cardiomegaly.jpg"),
        ("normal2.jpg (Clean Normal Radiograph)", r"C:\Users\shiva\Downloads\normal2.jpg"),
        ("Pleural Effusion.jpg", r"C:\Users\shiva\Downloads\Pleural Effusion.jpg"),
        ("Pneumonia.jpg", r"C:\Users\shiva\Downloads\Pneumonia.jpg"),
        ("normal.jpg (Compound Graphic with Text)", r"C:\Users\shiva\Downloads\normal.jpg")
    ]
    
    results_summary = {}
    
    for label, fpath in test_files:
        if not os.path.exists(fpath):
            print(f"Skipping {label} (not found at {fpath})")
            continue
            
        print(f"\n=======================================================")
        print(f"EVALUATING: {label}")
        print(f"=======================================================")
        
        with open(fpath, "rb") as f:
            img_bytes = f.read()
            
        res = service.predict(img_bytes, threshold=0.50)
        top = res["top_prediction"]
        print(f"Primary Impression:      {top['label']}")
        print(f"Has Findings Detected:   {res['has_findings']}")
        print(f"Highest Pathology Score: {top['highest_pathology']}")
        print(f"Grad-CAM Model Used:     {res['gradcam_model']}")
        print(f"Grad-CAM Available:      {bool(res['gradcam_image'])}")
        print(f"Inference Latency:       {res['inference_time_ms']} ms")
        print("\nFull 14-Class Ensemble Probabilities:")
        print(f"{'Rank':<5} {'Pathology':<22} {'Ensemble':<10} {'DenseNet (60%)':<16} {'ResNet (40%)':<14}")
        print("-" * 70)
        for rank, p in enumerate(res["predictions"], 1):
            dn_val = p["model_breakdown"].get("densenet121", 0.0)
            rn_val = p["model_breakdown"].get("resnet50", 0.0)
            marker = " *" if p["is_detected"] else ""
            print(f"{rank:<5} {p['label']:<22} {p['percentage']:>5.1f}%{marker:<3} {dn_val:>6.1f}%          {rn_val:>6.1f}%")

        results_summary[label] = {
            "top": top["label"],
            "has_findings": res["has_findings"],
            "highest_score": top["highest_pathology"]
        }
        
    return service, results_summary

def evaluate_on_nih_dataset(service, num_samples=300):
    print("\n" + "=" * 80)
    print(f"PART 2: LOCAL NIH DATASET EVALUATION ({num_samples} IMAGES)")
    print("=" * 80)
    
    data_dir = r"C:\Users\shiva\Documents\MediScan-AI\data\nih-chest-x-ray-14-224x224-resized"
    csv_path = os.path.join(data_dir, "Data_Entry_2017.csv")
    zip_path = r"C:\Users\shiva\Documents\MediScan-AI\data\nih-chest-x-ray-14-224x224-resized.zip"
    
    if not os.path.exists(csv_path) or not os.path.exists(zip_path):
        print(f"NIH dataset files missing: csv={os.path.exists(csv_path)}, zip={os.path.exists(zip_path)}")
        return
        
    df = pd.read_csv(csv_path)
    print(f"Loaded NIH metadata: {len(df)} total records.")
    
    # Stratified balance: pick samples with positive findings and normal findings
    df_abnormal = df[df['Finding Labels'] != 'No Finding'].sample(n=min(200, len(df)), random_state=42)
    df_normal = df[df['Finding Labels'] == 'No Finding'].sample(n=min(100, len(df)), random_state=42)
    eval_df = pd.concat([df_abnormal, df_normal]).sample(frac=1.0, random_state=42).reset_index(drop=True)
    eval_df = eval_df.iloc[:num_samples]
    
    print(f"Evaluation cohort: {len(eval_df)} images ({len(df_abnormal)} abnormal, {len(df_normal)} normal)")
    
    target_classes = service.classes
    num_classes = len(target_classes)
    
    # Ground truth matrix
    y_true = np.zeros((len(eval_df), num_classes), dtype=np.float32)
    for i, row in eval_df.iterrows():
        findings = [f.strip().replace(' ', '_').lower() for f in str(row['Finding Labels']).split('|')]
        for c_idx, c_name in enumerate(target_classes):
            if c_name.replace(' ', '_').lower() in findings:
                y_true[i, c_idx] = 1.0

    y_pred = np.zeros((len(eval_df), num_classes), dtype=np.float32)
    
    print("Reading images from zip and running inference...")
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zip_namelist = set(zf.namelist())
        processed = 0
        for i, row in eval_df.iterrows():
            img_filename = row['Image Index']
            zip_subpath = f"images-224/images-224/{img_filename}"
            if zip_subpath not in zip_namelist:
                # Try fallback subpath
                matches = [m for m in zip_namelist if m.endswith(img_filename)]
                if matches:
                    zip_subpath = matches[0]
                else:
                    continue
                    
            with zf.open(zip_subpath) as img_file:
                img_data = img_file.read()
                
            try:
                pil_img = Image.open(io.BytesIO(img_data)).convert('RGB')
                img_np = np.array(pil_img)
                ens_probs, _, _ = service.ensemble.predict(img_np)
                y_pred[i] = ens_probs
                processed += 1
                if processed % 50 == 0:
                    print(f"  Processed {processed}/{len(eval_df)} images...")
            except Exception as e:
                print(f"Error on {img_filename}: {e}")
                
    print(f"Completed inference on {processed} images. Calculating ROC-AUC metrics...")
    
    print("\n" + "-" * 70)
    print(f"{'Pathology':<22} {'Positives':<12} {'Negatives':<12} {'ROC-AUC':<10}")
    print("-" * 70)
    
    auc_scores = []
    for c_idx, c_name in enumerate(target_classes):
        pos_count = int(np.sum(y_true[:, c_idx]))
        neg_count = len(y_true) - pos_count
        if pos_count > 0 and neg_count > 0:
            try:
                auc = roc_auc_score(y_true[:, c_idx], y_pred[:, c_idx])
                auc_scores.append(auc)
                auc_str = f"{auc:.4f}"
            except Exception:
                auc_str = "N/A"
        else:
            auc_str = "N/A (no pos)"
        print(f"{c_name:<22} {pos_count:<12} {neg_count:<12} {auc_str:<10}")
        
    if auc_scores:
        macro_auc = np.mean(auc_scores)
        print("-" * 70)
        print(f"{'Mean Macro ROC-AUC':<46} {macro_auc:.4f}")
        print("Note: The model was trained on the NIH ChestX-ray14 dataset.")

if __name__ == "__main__":
    service, _ = test_five_images()
    evaluate_on_nih_dataset(service, num_samples=250)
