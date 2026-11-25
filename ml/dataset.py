import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

DISEASE_CLASSES = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass',
    'Nodule', 'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema',
    'Emphysema', 'Fibrosis', 'Pleural_Thickening', 'Hernia'
]

# Shared split configuration used by train.py, evaluate.py, and evaluate_app.py
DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VAL_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15
DEFAULT_SPLIT_SEED = 42


def filter_existing(df, img_dir):
    """Filter dataframe to rows whose Image Index file exists in img_dir."""
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Image directory not found: {img_dir}")
    disk_files = {entry.name for entry in os.scandir(img_dir) if entry.is_file()}
    filtered = df[df['Image Index'].isin(disk_files)].copy().reset_index(drop=True)
    return filtered


def get_transforms(split='train'):
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
    if split == 'train':
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(7),
            transforms.ToTensor(),
            normalize
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            normalize
        ])


class ChestXrayDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform
        self.labels = self._prepare_labels()

    def _prepare_labels(self):
        labels_matrix = np.zeros((len(self.df), len(DISEASE_CLASSES)), dtype=np.float32)
        for i, finding_str in enumerate(self.df['Finding Labels']):
            if finding_str == 'No Finding':
                continue
            findings = [f.strip() for f in str(finding_str).split('|')]
            for f in findings:
                # Handle space vs underscore variant (Pleural Thickening vs Pleural_Thickening)
                normalized_f = f.replace(' ', '_')
                for class_idx, class_name in enumerate(DISEASE_CLASSES):
                    if class_name.replace(' ', '_').lower() == normalized_f.lower():
                        labels_matrix[i, class_idx] = 1.0
        return labels_matrix

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = row['Image Index']
        img_path = os.path.join(self.img_dir, img_name)

        if not os.path.isfile(img_path):
            raise FileNotFoundError(f"Image file not found on disk: {img_path}")

        try:
            with Image.open(img_path) as img:
                image = img.convert('RGB')
        except Exception as e:
            raise RuntimeError(f"Failed to open/decode image {img_path}: {e}") from e

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return image, label, img_name


def split_by_patient(
    df,
    train_ratio=DEFAULT_TRAIN_RATIO,
    val_ratio=DEFAULT_VAL_RATIO,
    test_ratio=DEFAULT_TEST_RATIO,
    seed=DEFAULT_SPLIT_SEED,
    data_dir=None,
):
    """Split dataframe into patient-disjoint train, val, and test sets.

    If NIH official train_val_list.txt and test_list.txt exist in data_dir,
    uses them (splitting train_val by patient into train and val).
    """
    patient_col = 'Patient ID' if 'Patient ID' in df.columns else 'patient_id'

    if data_dir is not None:
        tv_path = os.path.join(data_dir, 'train_val_list.txt')
        test_path = os.path.join(data_dir, 'test_list.txt')
        if os.path.isfile(tv_path) and os.path.isfile(test_path):
            with open(tv_path, 'r', encoding='utf-8') as f:
                tv_files = {line.strip() for line in f if line.strip()}
            with open(test_path, 'r', encoding='utf-8') as f:
                test_files = {line.strip() for line in f if line.strip()}

            test_df = df[df['Image Index'].isin(test_files)].copy()
            tv_df = df[df['Image Index'].isin(tv_files)].copy()

            tv_patients = tv_df[patient_col].unique()
            rng = np.random.RandomState(seed)
            rng.shuffle(tv_patients)
            val_frac_of_tv = val_ratio / (train_ratio + val_ratio)
            n_val = int(len(tv_patients) * val_frac_of_tv)
            val_patients = set(tv_patients[:n_val])
            train_patients = set(tv_patients[n_val:])

            train_df = tv_df[tv_df[patient_col].isin(train_patients)].copy()
            val_df = tv_df[tv_df[patient_col].isin(val_patients)].copy()

            test_patients = set(test_df[patient_col].unique())
            assert train_patients.isdisjoint(val_patients), "Train and val patient sets overlap!"
            assert train_patients.isdisjoint(test_patients), "Train and test patient sets overlap!"
            assert val_patients.isdisjoint(test_patients), "Val and test patient sets overlap!"
            return train_df, val_df, test_df

    unique_patients = df[patient_col].unique().copy()
    rng = np.random.RandomState(seed)
    rng.shuffle(unique_patients)

    n_total = len(unique_patients)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_patients = set(unique_patients[:n_train])
    val_patients = set(unique_patients[n_train:n_train + n_val])
    test_patients = set(unique_patients[n_train + n_val:])

    assert train_patients.isdisjoint(val_patients), "Train and val patient sets overlap!"
    assert train_patients.isdisjoint(test_patients), "Train and test patient sets overlap!"
    assert val_patients.isdisjoint(test_patients), "Val and test patient sets overlap!"

    train_df = df[df[patient_col].isin(train_patients)].copy()
    val_df = df[df[patient_col].isin(val_patients)].copy()
    test_df = df[df[patient_col].isin(test_patients)].copy()

    return train_df, val_df, test_df


def get_dataloaders(train_df, val_df, test_df, img_dir, batch_size=16, num_workers=0):
    train_ds = ChestXrayDataset(train_df, img_dir, transform=get_transforms('train'))
    val_ds = ChestXrayDataset(val_df, img_dir, transform=get_transforms('val'))
    test_ds = ChestXrayDataset(test_df, img_dir, transform=get_transforms('test')) if test_df is not None else None

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers) if test_ds else None

    return train_loader, val_loader, test_loader
