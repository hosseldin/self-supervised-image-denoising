"""Malak's M2 U-Net architecture, preserved for M3. See reference_m2/."""
import torch
from torch import nn

class DoubleConv(nn.Module):
    def __init__(self, inChannels, outChannels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(inChannels, outChannels, 3, padding=1),
            nn.BatchNorm2d(outChannels),
            nn.ReLU(inplace=True),
            nn.Conv2d(outChannels, outChannels, 3, padding=1),
            nn.BatchNorm2d(outChannels),
            nn.ReLU(inplace=True),
        )

    def forward(self, image):
        return self.conv(image)

class N2VUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1 = DoubleConv(3, 32)
        self.down2 = DoubleConv(32, 64)
        self.down3 = DoubleConv(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.bottom = DoubleConv(128, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.conv1 = DoubleConv(64, 32)
        self.output = nn.Conv2d(32, 3, 1)

    def forward(self, image):
        skip1 = self.down1(image)
        skip2 = self.down2(self.pool(skip1))
        skip3 = self.down3(self.pool(skip2))
        bottom = self.bottom(self.pool(skip3))
        image = self.conv3(torch.cat([self.up3(bottom), skip3], dim=1))
        image = self.conv2(torch.cat([self.up2(image), skip2], dim=1))
        image = self.conv1(torch.cat([self.up1(image), skip1], dim=1))
        return self.output(image)
