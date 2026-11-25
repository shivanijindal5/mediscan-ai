import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from ml.dataset import (
    ChestXrayDataset,
    filter_existing,
    split_by_patient,
    get_transforms,
    DISEASE_CLASSES,
)
from ml.model import build_model, build_class_index_map


def evaluate_model(
    csv_path,
    img_dir,
    checkpoint_path,
    batch_size=32,
    threshold=0.5,
    device=None,
    num_workers=4,
    out_json=None,
    allow_class_reorder=True,
):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    raw_df = pd.read_csv(csv_path)
    df = filter_existing(raw_df, img_dir)
    data_dir = os.path.dirname(os.path.abspath(csv_path))
    _, _, test_df = split_by_patient(df, data_dir=data_dir)

    test_ds = ChestXrayDataset(test_df, img_dir, transform=get_transforms('test'))
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == 'cuda'),
    )

    model = build_model(
        num_classes=len(DISEASE_CLASSES),
        pretrained=False,
        checkpoint_path=checkpoint_path,
        device=device,
        expected_classes=DISEASE_CLASSES,
        allow_class_reorder=allow_class_reorder,
    )
    model.eval()

    ckpt_classes = getattr(model, 'checkpoint_classes', DISEASE_CLASSES)
    idx_map = build_class_index_map(ckpt_classes, DISEASE_CLASSES)
    if ckpt_classes != DISEASE_CLASSES:
        print(f"[Notice] Remapping checkpoint output indices from {ckpt_classes} -> {DISEASE_CLASSES}")

    all_targets = []
    all_probs = []

    with torch.no_grad():
        for images, labels, _ in test_loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.sigmoid(logits).cpu().numpy()
            probs = probs[:, idx_map]
            all_probs.append(probs)
            all_targets.append(labels.numpy())

    all_targets = np.vstack(all_targets)
    all_probs = np.vstack(all_probs)
    binary_preds = (all_probs >= threshold).astype(int)

    results = {}
    print('\n' + '=' * 86)
    print('MEDISCAN AI EVALUATION RESULTS (Test Samples: %d | Dropped Missing: %d)' % (
        len(test_df), len(raw_df) - len(df)
    ))
    print('=' * 86)
    print('%-20s | %-6s | %-8s | %-8s | %-9s | %-8s | %-8s' % (
        'Disease Finding', 'Pos', 'ROC-AUC', 'AP', 'Precision', 'Recall', 'F1'
    ))
    print('-' * 86)

    aucs = []
    aps = []
    for i, disease in enumerate(DISEASE_CLASSES):
        y_true = all_targets[:, i]
        y_pred_prob = all_probs[:, i]
        y_pred_bin = binary_preds[:, i]
        pos_count = int(y_true.sum())

        if len(np.unique(y_true)) > 1:
            auc = float(roc_auc_score(y_true, y_pred_prob))
            ap = float(average_precision_score(y_true, y_pred_prob))
            aucs.append(auc)
            aps.append(ap)
            auc_str = '%.4f' % auc
            ap_str = '%.4f' % ap
        else:
            auc = None
            ap = None
            auc_str = 'N/A*'
            ap_str = 'N/A*'

        prec = float(precision_score(y_true, y_pred_bin, zero_division=0))
        rec = float(recall_score(y_true, y_pred_bin, zero_division=0))
        f1 = float(f1_score(y_true, y_pred_bin, zero_division=0))

        results[disease] = {
            'pos_count': pos_count,
            'neg_count': int(len(y_true) - pos_count),
            'auc': auc,
            'ap': ap,
            'precision': prec,
            'recall': rec,
            'f1': f1,
        }
        print('%-20s | %-6d | %-8s | %-8s | %-9.4f | %-8.4f | %-8.4f' % (
            disease, pos_count, auc_str, ap_str, prec, rec, f1
        ))

    mean_auc = float(np.mean(aucs)) if aucs else 0.0
    mean_ap = float(np.mean(aps)) if aps else 0.0
    macro_f1 = float(f1_score(all_targets, binary_preds, average='macro', zero_division=0))
    micro_f1 = float(f1_score(all_targets, binary_preds, average='micro', zero_division=0))

    print('-' * 86)
    print('Mean ROC-AUC: %.4f | Mean AP: %.4f (across %d evaluated classes)' % (mean_auc, mean_ap, len(aucs)))
    print('Macro F1: %.4f | Micro F1: %.4f' % (macro_f1, micro_f1))
    print('=' * 86 + '\n')

    payload = {
        'checkpoint': checkpoint_path,
        'checkpoint_classes': ckpt_classes,
        'evaluated_classes': DISEASE_CLASSES,
        'raw_csv_rows': int(len(raw_df)),
        'existing_rows': int(len(df)),
        'test_samples': int(len(test_df)),
        'threshold': float(threshold),
        'per_class': results,
        'mean_auc': mean_auc,
        'mean_ap': mean_ap,
        'macro_f1': macro_f1,
        'micro_f1': micro_f1,
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)
        print(f"Saved evaluation results to {out_json}")

    return payload


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, required=True)
    parser.add_argument('--img-dir', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, default='models/mediscan_densenet121.pth')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--out-json', type=str, default=None)
    args = parser.parse_args()
    evaluate_model(
        args.csv,
        args.img_dir,
        args.checkpoint,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        threshold=args.threshold,
        out_json=args.out_json,
    )
