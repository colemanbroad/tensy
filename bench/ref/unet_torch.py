"""U-Net in PyTorch, the same model as unet.md, in the style of
milesial/Pytorch-UNet (modules for the parts, then the model), without
the options unet.md leaves out: bilinear upsampling, padding odd sizes,
and gradient checkpointing."""
import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    def __init__(self, c, d, m=None):
        super().__init__()
        m = m or d
        self.net = nn.Sequential(
            nn.Conv2d(c, m, 3, padding=1, bias=False),
            nn.BatchNorm2d(m),
            nn.ReLU(inplace=True),
            nn.Conv2d(m, d, 3, padding=1, bias=False),
            nn.BatchNorm2d(d),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(c, d))

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.up = nn.ConvTranspose2d(c, c // 2, 2, stride=2)
        self.conv = DoubleConv(c, d)

    def forward(self, x, s):
        return self.conv(torch.cat([s, self.up(x)], dim=1))


class UNet(nn.Module):
    def __init__(self, c, k):
        super().__init__()
        self.inc = DoubleConv(c, 64)
        self.d1 = Down(64, 128)
        self.d2 = Down(128, 256)
        self.d3 = Down(256, 512)
        self.d4 = Down(512, 1024)
        self.u1 = Up(1024, 512)
        self.u2 = Up(512, 256)
        self.u3 = Up(256, 128)
        self.u4 = Up(128, 64)
        self.out = nn.Conv2d(64, k, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.d1(x1)
        x3 = self.d2(x2)
        x4 = self.d3(x3)
        x5 = self.d4(x4)
        y = self.u4(self.u3(self.u2(self.u1(x5, x4), x3), x2), x1)
        return self.out(y)
