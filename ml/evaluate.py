import os
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from ml.dataset import ChestXrayDataset, split_by_patient, get_transforms, DISEASE_CLASSES
from ml.model import build_model
from torch.utils.data import DataLoader

def evaluate_model(csv_path, img_dir, checkpoint_path, batch_size=8, threshold=0.5, device=None):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    df = pd.read_csv(csv_path)
    _, _, test_df = split_by_patient(df, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15)
    
    test_ds = ChestXrayDataset(test_df, img_dir, transform=get_transforms('test'))
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    model = build_model(num_classes=len(DISEASE_CLASSES), checkpoint_path=checkpoint_path, device=device)
    model.eval()
    
    all_targets = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels, _ in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)
            all_targets.append(labels.numpy())
            
    all_targets = np.vstack(all_targets)
    all_probs = np.vstack(all_probs)
    binary_preds = (all_probs >= threshold).astype(int)
    
    results = {}
    print('\n' + '='*68)
    print('MEDISCAN AI EVALUATION RESULTS (Test Samples: %d)' % len(test_df))
    print('='*68)
    print('%-20s | %-8s | %-9s | %-8s | %-8s' % ('Disease Finding', 'AUC-ROC', 'Precision', 'Recall', 'F1'))
    print('-'*68)
    
    aucs = []
    for i, disease in enumerate(DISEASE_CLASSES):
        y_true = all_targets[:, i]
        y_pred_prob = all_probs[:, i]
        y_pred_bin = binary_preds[:, i]
        
        if len(np.unique(y_true)) > 1:
            auc = roc_auc_score(y_true, y_pred_prob)
            aucs.append(auc)
            auc_str = '%.4f' % auc
        else:
            auc = None
            auc_str = 'N/A*'
            
        prec = precision_score(y_true, y_pred_bin, zero_division=0)
        rec = recall_score(y_true, y_pred_bin, zero_division=0)
        f1 = f1_score(y_true, y_pred_bin, zero_division=0)
        
        results[disease] = {'auc': auc, 'precision': float(prec), 'recall': float(rec), 'f1': float(f1)}
        print('%-20s | %-8s | %-9.4f | %-8.4f | %-8.4f' % (disease, auc_str, prec, rec, f1))
        
    mean_auc = float(np.mean(aucs)) if aucs else 0.0
    macro_f1 = float(f1_score(all_targets, binary_preds, average='macro', zero_division=0))
    micro_f1 = float(f1_score(all_targets, binary_preds, average='micro', zero_division=0))
    
    print('-'*68)
    print('Mean ROC-AUC: %.4f (across %d evaluated classes)' % (mean_auc, len(aucs)))
    print('Macro F1: %.4f | Micro F1: %.4f' % (macro_f1, micro_f1))
    print('='*68 + '\n')
    
    return {
        'per_class': results,
        'mean_auc': mean_auc,
        'macro_f1': macro_f1,
        'micro_f1': micro_f1
    }

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, required=True)
    parser.add_argument('--img-dir', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, default='models/mediscan_densenet121.pth')
    parser.add_argument('--threshold', type=float, default=0.5)
    args = parser.parse_args()
    evaluate_model(args.csv, args.img_dir, args.checkpoint, threshold=args.threshold)
