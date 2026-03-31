import os
import logging
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from fno_utils import ResNet_FNO, BasicBlock, SpectralConv2d, NpyDataset

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    roc_auc_score
)
from sklearn.preprocessing import label_binarize


# =========================
# Config
# =========================
TEST_DIR = "../dataset/val"

CLASS_NAMES = ["no", "sphere", "vort"]
NUM_CLASSES = 3

BATCH_SIZE = 128
NUM_WORKERS = 32
MODEL_PATH = "model_checkpoint.pth" # Usually you want to change it to your best model path, e.g., output/best_fno_3class_npy.pth

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# =========================
# Evaluation
# =========================
@torch.no_grad()
def evaluate_model(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_preds = []
    all_probs = []

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        outputs = outputs.view(outputs.shape[0], -1) 
        loss = criterion(outputs, labels)

        probs = torch.softmax(outputs, dim=1)
        preds = torch.argmax(probs, dim=1)

        bs = images.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    avg_loss = total_loss / total_samples
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)

    return avg_loss, all_labels, all_preds, all_probs


def plot_multiclass_roc(y_true, y_prob, class_names):
    y_true_bin = label_binarize(y_true, classes=np.arange(len(class_names)))

    plt.figure(figsize=(8, 6))

    for i, class_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{class_name} (AUC = {roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Multiclass ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.savefig(f"roc_{timestamp}.png")
    logging.info(f"ROC curve saved as 'roc_{timestamp}.png'")


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"test_{timestamp}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler()
        ]
    )

    logging.info(f"Device: {DEVICE}")

    test_dataset = NpyDataset(TEST_DIR)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    x0, _ = test_dataset[0]
    logging.info(f"Input shape of one sample: {x0.shape}")
    logging.info(f"Classes: {test_dataset.classes}")

    # Initialize model using ResNet-18 config from train.py
    modes = 10
    model = ResNet_FNO(BasicBlock, [3, 4, 23, 3], num_classes=NUM_CLASSES, modes=modes).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    logging.info(f"Loaded model from: {MODEL_PATH}")

    total_params = sum(p.numel() for p in model.parameters())
    logging.info(f"Total number of parameters: {total_params}")

    criterion = nn.CrossEntropyLoss()

    test_loss, y_true, y_pred, y_prob = evaluate_model(model, test_loader, criterion, DEVICE)

    test_acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)

    y_true_bin = label_binarize(y_true, classes=np.arange(NUM_CLASSES))

    auc_per_class = {}
    for i, class_name in enumerate(CLASS_NAMES):
        auc_i = roc_auc_score(y_true_bin[:, i], y_prob[:, i])
        auc_per_class[class_name] = auc_i

    macro_auc = roc_auc_score(y_true_bin, y_prob, multi_class="ovr", average="macro")
    weighted_auc = roc_auc_score(y_true_bin, y_prob, multi_class="ovr", average="weighted")

    logging.info("\n===== Test Results =====")
    logging.info(f"Test Loss     : {test_loss:.4f}")
    logging.info(f"Test Accuracy : {test_acc:.4f}")

    logging.info("\nConfusion Matrix:\n" + str(cm))

    logging.info("\nClassification Report:\n" + report)

    logging.info("AUC per class:")
    for class_name, auc_value in auc_per_class.items():
        logging.info(f"{class_name:>8s}: {auc_value:.4f}")

    logging.info(f"Macro AUC    : {macro_auc:.4f}")
    logging.info(f"Weighted AUC : {weighted_auc:.4f}")

    plot_multiclass_roc(y_true, y_prob, CLASS_NAMES)


if __name__ == "__main__":
    main()