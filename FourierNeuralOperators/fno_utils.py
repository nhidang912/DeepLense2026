import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset

# =========================
# NPY Dataset
# =========================
class NpyDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.classes = {'no': 0, 'sphere': 1, 'vort': 2}
        self.filepaths = []
        self.labels = []
        
        for class_name, label in self.classes.items():
            class_dir = os.path.join(self.root_dir, class_name)
            if os.path.exists(class_dir):
                files = os.listdir(class_dir)
                for f in files:
                    if f.endswith('.npy'):
                        self.filepaths.append(os.path.join(class_dir, f))
                        self.labels.append(label)
                        
        if len(self.filepaths) == 0:
            raise ValueError(f"Dataset is empty. No .npy files found in '{root_dir}'.")

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        file_path = self.filepaths[idx]
        data = np.load(file_path)
        
        # If shape is (1, 150, 150), remove the first dimension to get (150, 150)
        if data.ndim == 3 and data.shape[0] == 1:
            data = data[0]
            
        # Add channel dimension to get (1, 150, 150)
        data = np.expand_dims(data, axis=0)   
            
        x = torch.from_numpy(data).float()
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y

# =========================
# Fourier Neural Operator 
# =========================
class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super(SpectralConv2d, self).__init__()
        """
        2D Fourier layer. It does FFT, linear transform, and Inverse FFT.    
        """
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1 
        self.modes2 = modes2

        self.scale = (1 / (in_channels * out_channels))
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, self.modes1, self.modes2, dtype=torch.cfloat))

    def compl_mul2d(self, input, weights):
        # (batch, in_channel, x,y ), (in_channel, out_channel, x,y) -> (batch, out_channel, x,y)
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        #Compute Fourier coefs
        x_ft = torch.fft.rfftn(x, dim=(-2,-1))

        # Multiply relevant Fourier modes
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.compl_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)

        #Return to physical space
        x = torch.fft.irfftn(out_ft, s=(x.size(-2), x.size(-1)))
        return x

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, modes=10):
        super(BasicBlock, self).__init__()
        self.conv1 = SpectralConv2d(in_planes, planes, modes1=modes, modes2=modes)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = SpectralConv2d(planes, planes, modes1=modes, modes2=modes)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                SpectralConv2d(in_planes, self.expansion*planes, modes1=modes, modes2=modes),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet_FNO(nn.Module):
    def __init__(self, block, num_blocks, num_classes=3, modes=10):
        super(ResNet_FNO, self).__init__()
        self.in_planes = 32

        self.conv1 = SpectralConv2d(1, 32, modes1=modes, modes2=modes)
        self.bn1 = nn.BatchNorm2d(32)
        self.layer1 = self._make_layer(block, 32, num_blocks[0], stride=1, modes=modes)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=1, modes=modes)
        self.layer3 = self._make_layer(block, 32, num_blocks[2], stride=1, modes=modes)
        self.layer4 = self._make_layer(block, 32, num_blocks[3], stride=1, modes=modes)
        self.linear1 = nn.Linear(32*37*37*block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride, modes=10):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride, modes))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.linear1(out)
        return out