import os
import time
import unittest
from conftest import temporary_test_client, register_and_login
from ml.ensemble import ModelEnsemble


class TestPhase2ServingFixes(unittest.TestCase):
    def test_non_chest_and_invalid_samples_rejected(self):
        non_chest_dir = os.path.join("tests", "external_samples", "non_chest")
        sample_files = sorted(os.listdir(non_chest_dir))
        self.assertGreaterEqual(len(sample_files), 3)

        with temporary_test_client() as client:
            headers = register_and_login(client)
            for _ in range(60):
                if client.get("/api/health").json().get("ensemble_ready"):
                    break
                time.sleep(0.5)
            for fname in sample_files:
                fpath = os.path.join(non_chest_dir, fname)
                with open(fpath, "rb") as f:
                    resp = client.post(
                        "/api/predict",
                        headers=headers,
                        files={"file": (fname, f.read(), "image/png")},
                    )
                self.assertEqual(resp.status_code, 200, f"Unexpected status for {fname}: {resp.text}")
                data = resp.json()
                self.assertFalse(
                    data["input_quality"]["accepted"],
                    f"Expected non-chest image {fname} to be rejected, got {data['input_quality']}",
                )
                self.assertFalse(data["has_findings"], f"Rejected image {fname} must not report findings")
                self.assertEqual(data["predictions"], [], f"Rejected image {fname} must return empty predictions")
                self.assertIn("model_info", data)
                self.assertNotEqual(data["threshold_type"], "clinical_calibrated_cutoff")

    def test_real_chest_xrays_accepted(self):
        cxr_dir = os.path.join("tests", "external_samples", "chest_xray")
        sample_files = sorted(os.listdir(cxr_dir))
        self.assertGreaterEqual(len(sample_files), 1)

        with temporary_test_client() as client:
            headers = register_and_login(client)
            for _ in range(60):
                if client.get("/api/health").json().get("ensemble_ready"):
                    break
                time.sleep(0.5)
            for fname in sample_files:
                fpath = os.path.join(cxr_dir, fname)
                with open(fpath, "rb") as f:
                    resp = client.post(
                        "/api/predict",
                        headers=headers,
                        files={"file": (fname, f.read(), "image/png")},
                    )
                self.assertEqual(resp.status_code, 200, f"Failed on {fname}: {resp.text}")
                data = resp.json()
                self.assertTrue(
                    data["input_quality"]["accepted"],
                    f"Real CXR {fname} should be accepted, got {data['input_quality']}",
                )
                self.assertEqual(len(data["predictions"]), 14)
                self.assertIn("model_info", data)
                self.assertIn("threshold_type", data)
                self.assertNotEqual(data["threshold_type"], "clinical_calibrated_cutoff")
                if not data["has_findings"] and data["top_prediction"]["confidence"] < 0.40:
                    self.assertTrue(data["low_confidence"])

    def test_ensemble_reports_missing_resnet_pathology_instead_of_copying(self):
        ens = ModelEnsemble.__new__(ModelEnsemble)
        ens.classes = ["Atelectasis", "Hernia"]
        ens.weights = {"densenet121": 0.6, "resnet50": 0.4, "efficientnet": 0.0}
        ens.last_missing_notes = []

        raw_outputs = {
            "densenet121": {"Atelectasis": 0.80, "Hernia": 0.70},
            "resnet50": {"Atelectasis": 0.40},  # Hernia missing from ResNet
        }
        ens_probs, ind_probs = ens.aggregate_outputs(raw_outputs)
        self.assertAlmostEqual(float(ind_probs["resnet50"][1]), 0.0, places=5)
        self.assertAlmostEqual(float(ens_probs[1]), 0.70, places=5)
        self.assertIn("Hernia: missing in resnet50", ens.last_missing_notes)


if __name__ == "__main__":
    unittest.main()
