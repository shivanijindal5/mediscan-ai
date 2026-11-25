import os
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch
from PIL import Image

from ml.dataset import (
    DISEASE_CLASSES,
    ChestXrayDataset,
    filter_existing,
    split_by_patient,
)
from ml.model import (
    MediScanDenseNet121,
    build_class_index_map,
    load_checkpoint_strictly,
)


class TestPhase1AuditFixes(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.img_dir = os.path.join(self.tmpdir.name, "images")
        os.makedirs(self.img_dir, exist_ok=True)

        # Create 10 real images (patients 1..10) and 2 missing rows (patients 11..12)
        rows = []
        for i in range(1, 13):
            fname = f"img_{i:03d}.png"
            if i <= 10:
                arr = np.full((32, 32), i * 20, dtype=np.uint8)
                Image.fromarray(arr).convert("RGB").save(os.path.join(self.img_dir, fname))
            rows.append({
                "Image Index": fname,
                "Finding Labels": "Cardiomegaly" if i % 2 == 0 else "No Finding",
                "Patient ID": i,
            })
        self.df = pd.DataFrame(rows)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_filter_existing_drops_missing(self):
        filtered = filter_existing(self.df, self.img_dir)
        self.assertEqual(len(filtered), 10)
        self.assertNotIn("img_011.png", set(filtered["Image Index"]))
        self.assertNotIn("img_012.png", set(filtered["Image Index"]))

    def test_dataset_raises_on_missing_image_no_black_fallback(self):
        ds = ChestXrayDataset(self.df, self.img_dir)
        with self.assertRaises(FileNotFoundError):
            _ = ds[10]  # img_011.png does not exist

    def test_split_by_patient_disjoint_and_official_lists(self):
        filtered = filter_existing(self.df, self.img_dir)
        train_df, val_df, test_df = split_by_patient(filtered)
        p_train = set(train_df["Patient ID"])
        p_val = set(val_df["Patient ID"])
        p_test = set(test_df["Patient ID"])
        self.assertTrue(p_train.isdisjoint(p_val))
        self.assertTrue(p_train.isdisjoint(p_test))
        self.assertTrue(p_val.isdisjoint(p_test))
        self.assertEqual(len(train_df) + len(val_df) + len(test_df), len(filtered))

        # Test official train_val_list.txt and test_list.txt support
        with open(os.path.join(self.tmpdir.name, "train_val_list.txt"), "w") as f:
            for i in range(1, 9):
                f.write(f"img_{i:03d}.png\n")
        with open(os.path.join(self.tmpdir.name, "test_list.txt"), "w") as f:
            for i in range(9, 11):
                f.write(f"img_{i:03d}.png\n")

        tr2, va2, te2 = split_by_patient(filtered, data_dir=self.tmpdir.name)
        self.assertEqual(set(te2["Image Index"]), {"img_009.png", "img_010.png"})
        self.assertEqual(len(tr2) + len(va2), 8)

    def test_strict_checkpoint_loading_and_class_order_mismatch(self):
        model = MediScanDenseNet121(num_classes=14, pretrained=False)
        ckpt_path = os.path.join(self.tmpdir.name, "test_ckpt.pth")
        alpha_classes = sorted(DISEASE_CLASSES)
        torch.save({
            "model_state_dict": model.state_dict(),
            "classes": alpha_classes,
        }, ckpt_path)

        # Must fail loudly when class order mismatches and allow_class_reorder=False
        with self.assertRaises(ValueError):
            load_checkpoint_strictly(model, ckpt_path, expected_classes=DISEASE_CLASSES, allow_class_reorder=False)

        # Must succeed when allow_class_reorder=True and map indices accurately
        ckpt = load_checkpoint_strictly(model, ckpt_path, expected_classes=DISEASE_CLASSES, allow_class_reorder=True)
        idx_map = build_class_index_map(ckpt["classes"], DISEASE_CLASSES)
        self.assertEqual([ckpt["classes"][i] for i in idx_map], DISEASE_CLASSES)

        # Must fail loudly on key mismatch (no silent strict=False)
        bad_ckpt_path = os.path.join(self.tmpdir.name, "bad_keys.pth")
        bad_sd = {k: v for k, v in model.state_dict().items() if "classifier" not in k}
        torch.save({"model_state_dict": bad_sd, "classes": DISEASE_CLASSES}, bad_ckpt_path)
        with self.assertRaises(RuntimeError):
            load_checkpoint_strictly(model, bad_ckpt_path, expected_classes=DISEASE_CLASSES)


if __name__ == "__main__":
    unittest.main()
