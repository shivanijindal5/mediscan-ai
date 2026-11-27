import os
import json
import time
import argparse
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score

from ml.dataset import (
    ChestXrayDataset,
    filter_existing,
    split_by_patient,
    DISEASE_CLASSES,
)
from ml.ensemble import ModelEnsemble


class _ValAppDataset(Dataset):
    def __init__(self, df, img_dir, ensemble):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.ensemble = ensemble

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_name = self.df.iloc[idx]["Image Index"]
        img_path = os.path.join(self.img_dir, img_name)
        with Image.open(img_path) as pil_img:
            img_np = np.array(pil_img.convert("RGB"))
        base_img = self.ensemble.preprocess_image(img_np)
        d_arr = self.ensemble.transforms["densenet121"](base_img)
        r_arr = self.ensemble.transforms["resnet50"](base_img)
        return torch.from_numpy(d_arr), torch.from_numpy(r_arr)


def tune_thresholds(
    csv_path,
    img_dir,
    batch_size=64,
    num_workers=4,
    out_thresholds="models/thresholds.json",
    out_results="results/threshold_tuning.json",
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw_df = pd.read_csv(csv_path)
    df = filter_existing(raw_df, img_dir)
    data_dir = os.path.dirname(os.path.abspath(csv_path))
    _, val_df, _ = split_by_patient(df, data_dir=data_dir)

    gt_ds = ChestXrayDataset(val_df, img_dir, transform=None)
    all_targets = gt_ds.labels

    ensemble = ModelEnsemble(device=device)
    dense_model = ensemble.models.get("densenet121")
    res_model = ensemble.models.get("resnet50")

    val_ds = _ValAppDataset(val_df, img_dir, ensemble)
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )

    all_probs = np.zeros((len(val_df), len(DISEASE_CLASSES)), dtype=np.float32)
    t0 = time.time()
    row_offset = 0

    for d_in, r_in in val_loader:
        bsz = d_in.size(0)
        d_in = d_in.to(device, non_blocking=True)
        r_in = r_in.to(device, non_blocking=True)
        with torch.no_grad():
            d_outs = dense_model(d_in).cpu().numpy() if dense_model is not None else None
            r_outs = res_model(r_in).cpu().numpy() if res_model is not None else None

        for b_i in range(bsz):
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
            all_probs[row_offset + b_i] = ens_probs

        row_offset += bsz
        if row_offset % 3000 < batch_size or row_offset == len(val_df):
            print(f"[tune_thresholds] Processed {row_offset}/{len(val_df)} ({time.time() - t0:.1f}s)")

    # Grid search per-class threshold maximizing F1 on validation split
    candidates = np.round(np.linspace(0.10, 0.90, 81), 2)
    per_class_thresholds = {}
    per_class_summary = {}
    tuned_preds = np.zeros_like(all_targets, dtype=int)
    base_preds = (all_probs >= 0.50).astype(int)

    for i, cls_name in enumerate(DISEASE_CLASSES):
        y_true = all_targets[:, i]
        y_prob = all_probs[:, i]
        base_f1 = float(f1_score(y_true, base_preds[:, i], zero_division=0))

        best_t = 0.50
        best_f1 = base_f1
        for t in candidates:
            pred = (y_prob >= t).astype(int)
            score = float(f1_score(y_true, pred, zero_division=0))
            if score > best_f1:
                best_f1 = score
                best_t = float(t)

        per_class_thresholds[cls_name] = best_t
        tuned_preds[:, i] = (y_prob >= best_t).astype(int)
        per_class_summary[cls_name] = {
            "pos_count": int(y_true.sum()),
            "base_f1_at_0.50": round(base_f1, 4),
            "tuned_threshold": best_t,
            "tuned_f1": round(best_f1, 4),
        }

    base_macro_f1 = float(f1_score(all_targets, base_preds, average="macro", zero_division=0))
    base_micro_f1 = float(f1_score(all_targets, base_preds, average="micro", zero_division=0))
    tuned_macro_f1 = float(f1_score(all_targets, tuned_preds, average="macro", zero_division=0))
    tuned_micro_f1 = float(f1_score(all_targets, tuned_preds, average="micro", zero_division=0))

    print("\n" + "=" * 72)
    print(f"VALIDATION THRESHOLD TUNING (Val Samples: {len(val_df)})")
    print(f"Baseline (0.50): Macro F1 = {base_macro_f1:.4f} | Micro F1 = {base_micro_f1:.4f}")
    print(f"Tuned (per-cls): Macro F1 = {tuned_macro_f1:.4f} | Micro F1 = {tuned_micro_f1:.4f}")
    print("=" * 72)

    improved = tuned_macro_f1 > base_macro_f1 + 0.01
    payload = {
        "thresholds": per_class_thresholds,
        "default_threshold": 0.50,
        "method": "validation_max_f1",
        "note": "Tuned on NIH ChestX-ray14 validation split (same dataset family as densenet121-res224-nih; not an external cohort).",
        "val_samples": int(len(val_df)),
        "baseline_macro_f1": round(base_macro_f1, 4),
        "baseline_micro_f1": round(base_micro_f1, 4),
        "tuned_macro_f1": round(tuned_macro_f1, 4),
        "tuned_micro_f1": round(tuned_micro_f1, 4),
        "improved": bool(improved),
        "per_class": per_class_summary,
    }

    os.makedirs(os.path.dirname(os.path.abspath(out_results)), exist_ok=True)
    with open(out_results, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved tuning report to {out_results}")

    if improved:
        os.makedirs(os.path.dirname(os.path.abspath(out_thresholds)), exist_ok=True)
        with open(out_thresholds, "w", encoding="utf-8") as f:
            json.dump({
                "thresholds": per_class_thresholds,
                "default_threshold": 0.50,
                "method": "validation_max_f1",
                "note": payload["note"],
                "val_samples": payload["val_samples"],
                "baseline_macro_f1": payload["baseline_macro_f1"],
                "tuned_macro_f1": payload["tuned_macro_f1"],
            }, f, indent=2)
        print(f"Saved per-class thresholds to {out_thresholds}")
    else:
        print("Tuning did not clearly improve Macro F1; not writing models/thresholds.json.")

    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True)
    parser.add_argument("--img-dir", type=str, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    tune_thresholds(args.csv, args.img_dir, batch_size=args.batch_size, num_workers=args.num_workers)
