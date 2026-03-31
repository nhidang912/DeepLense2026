import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

# =========================
# Residual Block
# =========================
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = out + identity
        out = self.relu(out)
        return out


# =========================
# ResNet-like Model
# =========================
class ResNetLike(nn.Module):
    def __init__(self, num_classes=3, dropout=0.1, in_channels=1):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.res_blocks = nn.Sequential(*[ResidualBlock(64) for _ in range(10)])

        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc1 = nn.Linear(64, 256)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.res_blocks(x)
        x = self.final_conv(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc_out(x)
        return x


# =========================
# NPY Dataset
# =========================
class NPYFolderDataset(Dataset):
    def __init__(self, root_dir, class_names=("no", "sphere", "vort"), normalize=True):
        self.root_dir = root_dir
        self.class_names = list(class_names)
        self.class_to_idx = {name: i for i, name in enumerate(self.class_names)}
        self.normalize = normalize

        self.samples = []
        for class_name in self.class_names:
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                raise FileNotFoundError(f"Missing class folder: {class_dir}")

            for fname in os.listdir(class_dir):
                if fname.endswith(".npy"):
                    fpath = os.path.join(class_dir, fname)
                    label = self.class_to_idx[class_name]
                    self.samples.append((fpath, label))

        if len(self.samples) == 0:
            raise ValueError(f"No .npy files found in {root_dir}")

    def __len__(self):
        return len(self.samples)

    def _to_chw(self, arr):
        """
        Convert array to PyTorch image format: [C, H, W]

        Supported 3D cases:
        - (H, W, C)
        - (C, H, W)

        Supported 2D case:
        - (H, W) -> becomes (1, H, W)
        """
        if arr.ndim == 2:
            arr = np.expand_dims(arr, axis=0)   # (1, H, W)

        elif arr.ndim == 3:
            # Heuristic:
            # if first dim is small, assume (C,H,W)
            # if last dim is small, assume (H,W,C)
            if arr.shape[0] in [1, 3]:
                pass  # already (C, H, W)
            elif arr.shape[-1] in [1, 3]:
                arr = np.transpose(arr, (2, 0, 1))  # (H, W, C) -> (C, H, W)
            else:
                raise ValueError(
                    f"Unsupported 3D array shape {arr.shape}. "
                    f"Expected (C,H,W) or (H,W,C) with C=1 or 3."
                )
        else:
            raise ValueError(f"Unsupported array ndim={arr.ndim}, shape={arr.shape}")

        return arr

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        arr = np.load(path).astype(np.float32)

        arr = self._to_chw(arr)

        if self.normalize:
            arr_min = arr.min()
            arr_max = arr.max()
            if arr_max > arr_min:
                arr = (arr - arr_min) / (arr_max - arr_min)

        x = torch.tensor(arr, dtype=torch.float32)
        y = torch.tensor(label, dtype=torch.long)

        return x, y
