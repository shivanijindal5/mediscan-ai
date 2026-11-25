import os
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)
from ml.dataset import (
    ChestXrayDataset,
    filter_existing,
    split_by_patient,
    DISEASE_CLASSES,
)
from ml.ensemble import ModelEnsemble

UNSEEN_DATA_NOTICE = (
    "IMPORTANT NOTICE: The served TorchXRayVision DenseNet-121 (densenet121-res224-nih) "
    "and ResNet-50 (resnet50-res512-all) models were trained on NIH ChestX-ray14 data. "
    "Therefore, this evaluation on the NIH ChestX-ray14 held-out test split is NOT a true "
    "unseen-data test."
)


def evaluate_served_ensemble(
    csv_path,
    img_dir,
    batch_size=32,
    threshold=0.5,
    device=None,
    max_samples=None,
    out_json="results/eval_served_ensemble.json",
):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    raw_df = pd.read_csv(csv_path)
    df = filter_existing(raw_df, img_dir)
    data_dir = os.path.dirname(os.path.abspath(csv_path))
    _, _, test_df = split_by_patient(df, data_dir=data_dir)

    if max_samples is not None and max_samples < len(test_df):
        test_df = test_df.iloc[:max_samples].copy().reset_index(drop=True)

    # Prepare ground truth using ChestXrayDataset._prepare_labels (same label encoding)
    gt_ds = ChestXrayDataset(test_df, img_dir, transform=None)
    all_targets = gt_ds.labels  # (N, 14)

    ensemble = ModelEnsemble(device=device)
    dense_model = ensemble.models.get("densenet121")
    res_model = ensemble.models.get("resnet50")

    all_probs = np.zeros((len(test_df), len(DISEASE_CLASSES)), dtype=np.float32)

    t_start = time.time()
    dense_batch = []
    res_batch = []
    batch_indices = []

    def _flush_batch():
        if not batch_indices:
            return
        d_in = torch.cat(dense_batch, dim=0)
        r_in = torch.cat(res_batch, dim=0)
        with torch.no_grad():
            d_outs = dense_model(d_in).cpu().numpy() if dense_model is not None else None
            r_outs = res_model(r_in).cpu().numpy() if res_model is not None else None

        for b_i, row_idx in enumerate(batch_indices):
            raw_outputs = {}
            if d_outs is not None:
                raw_outputs["densenet121"] = {
                    dense_model.pathologies[j]: float(d_outs[b_i, j])
                    for j in range(len(dense_model.pathologies))
                }
            if r_outs is not None:
                raw_outputs["resnet50"] = {
                    res_model.pathologies[j]: float(r_outs[b_i, j])
                    for j in range(len(res_model.pathologies))
                }
            ens_probs, _ = ensemble.aggregate_outputs(raw_outputs)
            all_probs[row_idx] = ens_probs

        dense_batch.clear()
        res_batch.clear()
        batch_indices.clear()

    for idx in range(len(test_df)):
        img_name = test_df.iloc[idx]["Image Index"]
        img_path = os.path.join(img_dir, img_name)
        if not os.path.isfile(img_path):
            raise FileNotFoundError(f"Image file not found: {img_path}")
        with Image.open(img_path) as pil_img:
            img_np = np.array(pil_img.convert("RGB"))

        # Uses the exact same prepare_tensors path as backend/service.py
        d_tensor, r_tensor = ensemble.prepare_tensors(img_np)
        dense_batch.append(d_tensor)
        res_batch.append(r_tensor)
        batch_indices.append(idx)

        if len(batch_indices) >= batch_size:
            _flush_batch()

        if (idx + 1) % 2000 == 0 or (idx + 1) == len(test_df):
            elapsed = time.time() - t_start
            print(f"[evaluate_app] Processed {idx + 1}/{len(test_df)} images ({elapsed:.1f}s)")

    _flush_batch()

    binary_preds = (all_probs >= threshold).astype(int)

    results = {}
    print("\n" + "=" * 88)
    print(f"SERVED MODEL ENSEMBLE EVALUATION (Test Samples: {len(test_df)} | Device: {device})")
    print(UNSEEN_DATA_NOTICE)
    print("=" * 88)
    print("%-20s | %-6s | %-8s | %-8s | %-9s | %-8s | %-8s" % (
        "Disease Finding", "Pos", "ROC-AUC", "AP", "Precision", "Recall", "F1"
    ))
    print("-" * 88)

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
            auc_str = "%.4f" % auc
            ap_str = "%.4f" % ap
        else:
            auc = None
            ap = None
            auc_str = "N/A*"
            ap_str = "N/A*"

        prec = float(precision_score(y_true, y_pred_bin, zero_division=0))
        rec = float(recall_score(y_true, y_pred_bin, zero_division=0))
        f1 = float(f1_score(y_true, y_pred_bin, zero_division=0))

        results[disease] = {
            "pos_count": pos_count,
            "neg_count": int(len(y_true) - pos_count),
            "auc": auc,
            "ap": ap,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
        print("%-20s | %-6d | %-8s | %-8s | %-9.4f | %-8.4f | %-8.4f" % (
            disease, pos_count, auc_str, ap_str, prec, rec, f1
        ))

    mean_auc = float(np.mean(aucs)) if aucs else 0.0
    mean_ap = float(np.mean(aps)) if aps else 0.0
    macro_f1 = float(f1_score(all_targets, binary_preds, average="macro", zero_division=0))
    micro_f1 = float(f1_score(all_targets, binary_preds, average="micro", zero_division=0))

    print("-" * 88)
    print("Mean ROC-AUC: %.4f | Mean AP: %.4f (across %d evaluated classes)" % (mean_auc, mean_ap, len(aucs)))
    print("Macro F1: %.4f | Micro F1: %.4f" % (macro_f1, micro_f1))
    print("=" * 88 + "\n")

    payload = {
        "notice": UNSEEN_DATA_NOTICE,
        "models": ensemble.status,
        "ensemble_weights": ensemble.weights,
        "evaluated_classes": DISEASE_CLASSES,
        "raw_csv_rows": int(len(raw_df)),
        "existing_rows": int(len(df)),
        "test_samples": int(len(test_df)),
        "threshold": float(threshold),
        "per_class": results,
        "mean_auc": mean_auc,
        "mean_ap": mean_ap,
        "macro_f1": macro_f1,
        "micro_f1": micro_f1,
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved served ensemble evaluation results to {out_json}")

    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--img-dir", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--out-json", type=str, default="results/eval_served_ensemble.json")
    args = parser.parse_args()
    evaluate_served_ensemble(
        args.csv,
        args.img_dir,
        batch_size=args.batch_size,
        threshold=args.threshold,
        max_samples=args.max_samples,
        out_json=args.out_json,
    )
