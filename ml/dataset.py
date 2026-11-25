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
        
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception:
            # Fallback for missing/corrupted file during sanity or training
            image = Image.new('RGB', (224, 224), color=0)

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return image, label, img_name

def split_by_patient(df, train_ratio=0.7, val_ratio=0.1, test_ratio=0.2, seed=42):
    patient_col = 'Patient ID' if 'Patient ID' in df.columns else 'patient_id'
    unique_patients = df[patient_col].unique()
    
    np.random.seed(seed)
    np.random.shuffle(unique_patients)
    
    n_total = len(unique_patients)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    train_patients = set(unique_patients[:n_train])
    val_patients = set(unique_patients[n_train:n_train + n_val])
    test_patients = set(unique_patients[n_train + n_val:])
    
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
