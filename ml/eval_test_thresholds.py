import os
import json
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score

from ml.dataset import ChestXrayDataset, filter_existing, split_by_patient, DISEASE_CLASSES
from ml.ensemble import ModelEnsemble


class TestAppDataset(Dataset):
    def __init__(self, df, img_dir, ens):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.ens = ens

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        p = os.path.join(self.img_dir, self.df.iloc[idx]["Image Index"])
        with Image.open(p) as im:
            arr = np.array(im.convert("RGB"))
        base = self.ens.preprocess_image(arr)
        return (
            torch.from_numpy(self.ens.transforms["densenet121"](base)),
            torch.from_numpy(self.ens.transforms["resnet50"](base)),
        )


def main():
    csv_path = r"C:\Users\shiva\Documents\MediScan-AI\data\nih-chest-x-ray-14-224x224-resized\Data_Entry_2017.csv"
    img_dir = r"C:\Users\shiva\Documents\MediScan-AI\data\nih-chest-x-ray-14-224x224-resized\images-224\images-224"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    raw_df = pd.read_csv(csv_path)
    df = filter_existing(raw_df, img_dir)
    _, _, test_df = split_by_patient(df, data_dir=os.path.dirname(csv_path))

    gt_ds = ChestXrayDataset(test_df, img_dir, transform=None)
    y_true = gt_ds.labels

    ens = ModelEnsemble(device=device)
    dm, rm = ens.models["densenet121"], ens.models["resnet50"]
    loader = DataLoader(
        TestAppDataset(test_df, img_dir, ens),
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=(device == "cuda"),
    )

    probs = np.zeros((len(test_df), len(DISEASE_CLASSES)), dtype=np.float32)
    off = 0
    for d_in, r_in in loader:
        b = d_in.size(0)
        d_in, r_in = d_in.to(device, non_blocking=True), r_in.to(device, non_blocking=True)
        with torch.no_grad():
            do = dm(d_in).cpu().numpy()
            ro = rm(r_in).cpu().numpy()
        for i in range(b):
            raw_out = {
                "densenet121": {dm.pathologies[j]: float(do[i, j]) for j in range(len(dm.pathologies))},
                "resnet50": {rm.pathologies[j]: float(ro[i, j]) for j in range(len(rm.pathologies))},
            }
            ep, _ = ens.aggregate_outputs(raw_out)
            probs[off + i] = ep
        off += b

    with open("models/thresholds.json", "r", encoding="utf-8") as f:
        tuned_map = json.load(f)["thresholds"]

    fixed_preds = (probs >= 0.50).astype(int)
    tuned_preds = np.zeros_like(fixed_preds)
    for idx, c in enumerate(DISEASE_CLASSES):
        tuned_preds[:, idx] = (probs[:, idx] >= tuned_map[c]).astype(int)

    per_class = {}
    for idx, c in enumerate(DISEASE_CLASSES):
        yt = y_true[:, idx]
        fp, tp = fixed_preds[:, idx], tuned_preds[:, idx]
        per_class[c] = {
            "pos_count": int(yt.sum()),
            "tuned_threshold": tuned_map[c],
            "fixed_0.50": {
                "precision": round(float(precision_score(yt, fp, zero_division=0)), 4),
                "recall": round(float(recall_score(yt, fp, zero_division=0)), 4),
                "f1": round(float(f1_score(yt, fp, zero_division=0)), 4),
            },
            "tuned": {
                "precision": round(float(precision_score(yt, tp, zero_division=0)), 4),
                "recall": round(float(recall_score(yt, tp, zero_division=0)), 4),
                "f1": round(float(f1_score(yt, tp, zero_division=0)), 4),
            },
        }

    out = {
        "split": "NIH held-out test split",
        "test_samples": len(test_df),
        "fixed_0.50_macro_f1": round(float(f1_score(y_true, fixed_preds, average="macro", zero_division=0)), 4),
        "fixed_0.50_micro_f1": round(float(f1_score(y_true, fixed_preds, average="micro", zero_division=0)), 4),
        "tuned_macro_f1": round(float(f1_score(y_true, tuned_preds, average="macro", zero_division=0)), 4),
        "tuned_micro_f1": round(float(f1_score(y_true, tuned_preds, average="micro", zero_division=0)), 4),
        "per_class": per_class,
    }
    with open("results/test_split_thresholds_comparison.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Fixed 0.50 -> Macro F1:", out["fixed_0.50_macro_f1"], "Micro F1:", out["fixed_0.50_micro_f1"])
    print("Tuned JSON -> Macro F1:", out["tuned_macro_f1"], "Micro F1:", out["tuned_micro_f1"])


if __name__ == "__main__":
    main()
