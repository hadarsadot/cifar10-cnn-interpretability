"""CNN architectures for CIFAR-10 classification."""

import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    """3-block CNN. Channel width grows with depth (64 -> 128 -> 256).

    Each block is Conv(3x3, pad=1) -> BatchNorm -> ReLU -> MaxPool(2x2).
    Global average pooling replaces a flatten + large FC head, which keeps the
    parameter count low and acts as a regularizer.
    """

    def __init__(self, dropout=0.3):
        super().__init__()

        # Conv block 1: 3 -> 64, spatial: 32x32 -> 16x16
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        # Conv block 2: 64 -> 128, spatial: 16x16 -> 8x8
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        # Conv block 3: 128 -> 256, spatial: 8x8 -> 4x4
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # -> (N, 64, 16, 16)
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # -> (N, 128, 8, 8)
        x = self.pool(F.relu(self.bn3(self.conv3(x))))  # -> (N, 256, 4, 4)
        x = self.gap(x)                                 # -> (N, 256, 1, 1)
        x = self.flatten(x)                             # -> (N, 256)
        x = self.dropout(x)
        return self.fc(x)                               # -> (N, 10)


class CNN4(nn.Module):
    """4-block variant: adds a 256 -> 512 block for higher capacity.

    This is the architecture that produced the best result (88.45% test accuracy).
    """

    def __init__(self, dropout=0.3):
        super().__init__()

        # Conv block 1: 3 -> 64, spatial: 32x32 -> 16x16
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(64)

        # Conv block 2: 64 -> 128, spatial: 16x16 -> 8x8
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(128)

        # Conv block 3: 128 -> 256, spatial: 8x8 -> 4x4
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1)
        self.bn3 = nn.BatchNorm2d(256)

        # Conv block 4: 256 -> 512, spatial: 4x4 -> 2x2
        self.conv4 = nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(512)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(512, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))  # -> (N, 64, 16, 16)
        x = self.pool(F.relu(self.bn2(self.conv2(x))))  # -> (N, 128, 8, 8)
        x = self.pool(F.relu(self.bn3(self.conv3(x))))  # -> (N, 256, 4, 4)
        x = self.pool(F.relu(self.bn4(self.conv4(x))))  # -> (N, 512, 2, 2)
        x = self.gap(x)                                 # -> (N, 512, 1, 1)
        x = self.flatten(x)                             # -> (N, 512)
        x = self.dropout(x)
        return self.fc(x)                               # -> (N, 10)
