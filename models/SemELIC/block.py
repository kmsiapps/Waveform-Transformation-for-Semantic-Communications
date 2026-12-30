"""Bottleneck used by the small image codec."""
from torch import nn


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        reduced = channels // 2
        self.conv1 = nn.Conv2d(channels, reduced, 1)
        self.conv2 = nn.Conv2d(reduced, reduced, 3, padding=1)
        self.conv3 = nn.Conv2d(reduced, channels, 1)
        self.relu = nn.ReLU(inplace=True)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, features):
        hidden = self.relu(self.conv1(features))
        hidden = self.relu2(self.conv2(hidden))
        return features + self.conv3(hidden)
