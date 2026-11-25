import os
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from ml.dataset import (
    ChestXrayDataset,
    filter_existing,
    split_by_patient,
    get_dataloaders,
    DISEASE_CLASSES,
)
from ml.model import build_model


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for images, labels, _ in dataloader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
    return running_loss / len(dataloader.dataset)


def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        for images, labels, _ in dataloader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            running_loss += loss.item() * images.size(0)
    return running_loss / len(dataloader.dataset)


def train(csv_path, img_dir, output_dir='models', epochs=5, batch_size=8, lr=1e-4, device=None):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    os.makedirs(output_dir, exist_ok=True)
    raw_df = pd.read_csv(csv_path)
    df = filter_existing(raw_df, img_dir)
    data_dir = os.path.dirname(os.path.abspath(csv_path))
    train_df, val_df, test_df = split_by_patient(df, data_dir=data_dir)

    train_loader, val_loader, _ = get_dataloaders(train_df, val_df, test_df, img_dir, batch_size=batch_size)

    model = build_model(num_classes=len(DISEASE_CLASSES), pretrained=True, device=device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=1)

    best_val_loss = float('inf')
    best_model_path = os.path.join(output_dir, 'mediscan_densenet121.pth')

    print(
        f'Starting training on device: {device} | Raw CSV: {len(raw_df)} | '
        f'Existing on disk: {len(df)} (Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)})'
    )
    for epoch in range(1, epochs + 1):
        start_t = time.time()
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = validate_epoch(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        elapsed = time.time() - start_t

        print(f'Epoch {epoch}/{epochs} [{elapsed:.1f}s] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'classes': DISEASE_CLASSES,
                'architecture': 'DenseNet-121'
            }
            torch.save(checkpoint, best_model_path)
            print(f'  --> Saved best model checkpoint to {best_model_path}')

    return best_model_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, required=True)
    parser.add_argument('--img-dir', type=str, required=True)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    train(args.csv, args.img_dir, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr)
