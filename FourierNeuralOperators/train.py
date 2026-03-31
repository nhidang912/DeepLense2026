import os
import random
import time
import timeit
import linecache
import math
from operator import itemgetter
import numpy as np
from numpy import zeros
import logging
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman'] + plt.rcParams['font.serif']
#################

import torch
import torch.nn as nn
import torch.nn.functional as F

import operator
from functools import reduce
from functools import partial

import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import random
from torch.utils.data import Dataset, DataLoader
from itertools import cycle

if torch.cuda.is_available():
    device = torch.device("cuda")  # GPU available
else:
    device = torch.device("cpu")  # Only CPU available
    torch.set_num_threads(76)
    os.environ["OMP_NUM_THREADS"] = "76"
    os.environ["MKL_NUM_THREADS"] = "76"

torch.manual_seed(0)

import glob

from fno_utils import NpyDataset, SpectralConv2d, BasicBlock, ResNet_FNO

#######################################

def register_activation_debug_hooks(model):
    hooks = []

    def make_hook(name):
        def hook(module, inputs, output):
            if not isinstance(output, torch.Tensor):
                return

            out = output.detach()

            mean = out.mean().item()
            std = out.std().item()
            min_val = out.min().item()
            max_val = out.max().item()

            zero_frac = None
            if isinstance(module, nn.ReLU):
                zero_frac = (out == 0).float().mean().item()

            # flatten each sample to measure whether different inputs look too similar
            if out.shape[0] > 1:
                flat = out.view(out.shape[0], -1)
                sample_means = flat.mean(dim=1)
                sample_stds = flat.std(dim=1)
                inter_sample_std = sample_means.std().item()
            else:
                sample_stds = torch.tensor([out.view(-1).std().item()])
                inter_sample_std = 0.0

            msg = (
                f"{name:7s} | "
                f"shape={tuple(out.shape)} | "
                f"mean={mean:+.4e} | std={std:.4e} | "
                f"min={min_val:+.4e} | max={max_val:+.4e} | "
                f"sample_std_mean={sample_stds.mean().item():.4e} | "
                f"inter_sample_mean_std={inter_sample_std:.4e}"
            )

            if zero_frac is not None:
                msg += f" | zero_frac={zero_frac:.4f}"

            print(msg)

        return hook

    for name, module in model.named_modules():
        if isinstance(module, (
            nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.GroupNorm,
            nn.ReLU, nn.LeakyReLU, nn.GELU, nn.MaxPool2d,
            nn.AdaptiveAvgPool2d, SpectralConv2d
        )):
            hooks.append(module.register_forward_hook(make_hook(name)))

    return hooks


def remove_hooks(hooks):
    for h in hooks:
        h.remove()

#################################
# Initialize the model, loss function, and optimizer
modes = 10
width = 32

model = ResNet_FNO(BasicBlock, [3, 4, 23, 3], num_classes=3, modes=modes)  # ResNet-18 configuration
model = model.to(device)
loss_function = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

total_params = sum(p.numel() for p in model.parameters())
print(f"Total number of parameters: {total_params}")

# Set up datasets and dataloaders
train_dataset = NpyDataset(os.path.join('../dataset', 'train'))
val_dataset = NpyDataset(os.path.join('../dataset', 'val'))
# train_dataset = NpyDataset(os.path.join('../dataset_sample', 'train'))
# val_dataset = NpyDataset(os.path.join('../dataset_sample', 'val'))

train_loader = DataLoader(
    train_dataset, 
    batch_size=128, 
    shuffle=True,
    num_workers=32,          # Utilize multiple CPU cores for data loading
    pin_memory=False,        # False for CPU only node to optimize memory
    prefetch_factor=4,       # Prefetch batches to speed up reading 150x150 NPY loads
    persistent_workers=True  # Avoid worker initialization overhead
    
)
val_loader = DataLoader(
    val_dataset, 
    batch_size=128, 
    shuffle=False,
    num_workers=32,          # Utilize multiple CPU cores for data loading
    pin_memory=False,        # False for CPU only node to optimize memory
    prefetch_factor=4,       # Prefetch batches to speed up reading
    persistent_workers=True  # Avoid worker initialization overhead
)


class EarlyStopping:
    """
    Stop training if validation accuracy does not improve for `patience` epochs.
    """
    def __init__(self, patience=10, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0
        self.early_stop = False

    def step(self, score):
        if self.best_score is None:
            self.best_score = score
            self.counter = 0
            return False

        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return self.early_stop

log_filename = f"train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_filename),
        logging.StreamHandler()
    ]
)

# Training loop
num_epochs = 500
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

best_val_loss = float('inf')
early_stopper = EarlyStopping(patience=20)

for epoch in range(num_epochs):

    running_loss = 0.0
    running_correct = 0
    total = 0
    model.train()

    for inputs, targets in train_loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        # If output includes extra dimension mapping [batch, 1, 3] -> [batch, 3], squeeze properly
        outputs = outputs.view(outputs.shape[0], -1) 
        loss = loss_function(outputs, targets)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * inputs.size(0)
        preds = torch.argmax(outputs, dim=1)
        running_correct += (preds == targets).sum().item()
        total += targets.size(0)
        
    avg_loss = running_loss / total
    avg_acc = running_correct / total
    train_losses.append(avg_loss)
    train_accuracies.append(avg_acc)

    model.eval()
    hooks = register_activation_debug_hooks(model)
    debug_done = False

	
    # Begin validation
    val_loss = 0.0
    val_correct = 0
    val_total = 0
    val_softmax_outputs_list = []
    val_outputs_list = []
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            outputs = model(inputs).view(inputs.shape[0], -1)
            loss = loss_function(outputs, targets)
            val_loss += loss.item() * inputs.size(0)
            
            preds = torch.argmax(outputs, dim=1)
            if len(val_softmax_outputs_list)     < 100:  # Only log the first 100 for brevity
                val_softmax_outputs_list.extend(
                    [[round(float(p), 4) for p in row]
                    for row in torch.softmax(outputs, dim=1).detach().cpu().tolist()]
                )
                val_outputs_list.extend(preds.detach().cpu().tolist())
            val_correct += (preds == targets).sum().item()
            val_total += targets.size(0)
            if not debug_done:
                debug_done = True
                remove_hooks(hooks)

    avg_val_loss = val_loss / val_total
    avg_val_acc = val_correct / val_total
    val_losses.append(avg_val_loss)
    val_accuracies.append(avg_val_acc)
    print(f"Validation Softmax Outputs: {val_softmax_outputs_list}")
    print(f"Validation Outputs: {val_outputs_list}")

    logging.info(
        f"Epoch [{epoch+1:03d}/{num_epochs}] "
        f"train_loss={avg_loss:.4f} train_acc={avg_acc:.4f} "
        f"val_loss={avg_val_loss:.4f} val_acc={avg_val_acc:.4f}"
    )

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        torch.save(model.state_dict(), 'model_checkpoint.pth')
        print("Saved new best model")

    # Early stopping (we can monitor negative val_loss to act like a score where higher is better)
    early_stopper.step(-avg_val_loss)
    if early_stopper.early_stop:
        logging.info(f"Early stopping at epoch {epoch+1}")
        break



# Function for plotting the training loss based on epoch
def plot_loss(train_losses, val_losses):
    plt.figure()
    plt.plot(range(1, len(train_losses) + 1), train_losses, label='Training Loss')
    plt.plot(range(1, len(val_losses) + 1), val_losses, label='Validation Loss')
    plt.yscale('log')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss vs. Epoch')
    plt.legend()
    plt.savefig('Loss_History.png', dpi=300)
    plt.clf()
    plt.show()

plot_loss(train_losses,val_losses)
