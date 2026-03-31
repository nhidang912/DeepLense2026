import os
import copy
import time
import logging
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from resnet_utils import ResidualBlock, ResNetLike, NPYFolderDataset

# =========================
# Config
# =========================
DATA_DIR = "dataset"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "val")

CLASS_NAMES = ["no", "sphere", "vort"]
NUM_CLASSES = 3

BATCH_SIZE = 32
LR = 1e-3
NUM_EPOCHS = 100
PATIENCE = 10
DROPOUT = 0.1
NUM_WORKERS = 40

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# Dataloaders
# =========================
def get_dataloaders():
    train_dataset = NPYFolderDataset(TRAIN_DIR, class_names=CLASS_NAMES, normalize=True)
    val_dataset = NPYFolderDataset(VAL_DIR, class_names=CLASS_NAMES, normalize=True)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader, train_dataset


# =========================
# Metrics
# =========================
def compute_accuracy(outputs, labels):
    preds = torch.argmax(outputs, dim=1)
    return (preds == labels).float().mean().item()


class EarlyStopping:
    def __init__(self, patience=10):
        self.patience = patience
        self.best_loss = float("inf")
        self.counter = 0
        self.best_state = None
        self.stop = False

    def step(self, val_loss, model):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            self.best_state = copy.deepcopy(model.state_dict())
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True


# =========================
# Train / Validate
# =========================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    total_count = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        bs = images.size(0)
        total_loss += loss.item() * bs
        total_acc += compute_accuracy(outputs, labels) * bs
        total_count += bs

    return total_loss / total_count, total_acc / total_count


@torch.no_grad()
def validate_one_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_count = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        bs = images.size(0)
        total_loss += loss.item() * bs
        total_acc += compute_accuracy(outputs, labels) * bs
        total_count += bs

    return total_loss / total_count, total_acc / total_count


# =========================
# Main
# =========================
def main():
    log_filename = f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()
        ]
    )

    logging.info(f"Device: {DEVICE}")

    train_loader, val_loader, train_dataset = get_dataloaders()
    logging.info(f"class_to_idx: {train_dataset.class_to_idx}")

    # infer input channels from first sample
    x0, y0 = train_dataset[0]
    in_channels = x0.shape[0]
    logging.info(f"Sample shape: {x0.shape}")

    model = ResNetLike(
        num_classes=NUM_CLASSES,
        dropout=DROPOUT,
        in_channels=in_channels
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    early_stopper = EarlyStopping(patience=PATIENCE)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    start = time.time()

    for epoch in range(NUM_EPOCHS):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, DEVICE)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        logging.info(
            f"Epoch [{epoch+1:03d}/{NUM_EPOCHS}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
        )

        early_stopper.step(val_loss, model)
        if early_stopper.stop:
            logging.info(f"Early stopping at epoch {epoch+1}")
            break

    elapsed = (time.time() - start) / 60
    logging.info(f"Training time: {elapsed:.2f} min")

    if early_stopper.best_state is not None:
        model.load_state_dict(early_stopper.best_state)

    torch.save(model.state_dict(), "best_resnet_like_3class_npy.pth")
    logging.info("Saved model: best_resnet_like_3class_npy.pth")


if __name__ == "__main__":
    main()