"""UNETR in PyTorch, the same model as unetr.md, in the style of
MONAI's UNETR (modules for the parts, then the model), without the
options unetr.md leaves out: dropout, the perceptron patch embedding,
other norms and activations, and choosing the block sizes."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, m, h):
        super().__init__()
        self.h = h
        self.qkv = nn.Linear(m, 3 * m, bias=False)
        self.out = nn.Linear(m, m)

    def forward(self, x):
        b, n, m = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v)
        return self.out(a.transpose(1, 2).reshape(b, n, m))


class Block(nn.Module):
    def __init__(self, m, h, f):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(m), nn.LayerNorm(m)
        self.attn = Attention(m, h)
        self.mlp = nn.Sequential(nn.Linear(m, f), nn.GELU(), nn.Linear(f, m))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class ViT(nn.Module):
    def __init__(self, a, size, m=768, h=12, f=3072, layers=12):
        super().__init__()
        self.embed = nn.Conv3d(a, m, 16, stride=16)
        self.pos = nn.Parameter(torch.zeros(1, (size // 16) ** 3, m))
        self.blocks = nn.ModuleList(Block(m, h, f) for _ in range(layers))
        self.norm = nn.LayerNorm(m)

    def forward(self, x):
        x = self.embed(x).flatten(2).transpose(1, 2) + self.pos
        hidden = []
        for blk in self.blocks:
            x = blk(x)
            hidden.append(x)
        return self.norm(x), hidden


class Res(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.c1 = nn.Conv3d(c, d, 3, padding=1, bias=False)
        self.c2 = nn.Conv3d(d, d, 3, padding=1, bias=False)
        self.n1, self.n2 = nn.InstanceNorm3d(d), nn.InstanceNorm3d(d)
        self.proj = None
        if c != d:
            self.proj = nn.Sequential(nn.Conv3d(c, d, 1, bias=False),
                                      nn.InstanceNorm3d(d))

    def forward(self, x):
        y = F.leaky_relu(self.n1(self.c1(x)), 0.01)
        y = self.n2(self.c2(y))
        r = x if self.proj is None else self.proj(x)
        return F.leaky_relu(y + r, 0.01)


def upconv(c, d):
    return nn.ConvTranspose3d(c, d, 2, stride=2, bias=False)


class PrUp(nn.Module):
    def __init__(self, m, d, steps):
        super().__init__()
        self.init = upconv(m, d)
        self.steps = nn.ModuleList(
            nn.Sequential(upconv(d, d), Res(d, d)) for _ in range(steps))

    def forward(self, x):
        x = self.init(x)
        for s in self.steps:
            x = s(x)
        return x


class Up(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.up = upconv(c, d)
        self.res = Res(2 * d, d)

    def forward(self, x, s):
        return self.res(torch.cat([self.up(x), s], dim=1))


class UNETR(nn.Module):
    def __init__(self, a, k, size, fs=16, m=768):
        super().__init__()
        self.g = size // 16
        self.vit = ViT(a, size, m)
        self.e1 = Res(a, fs)
        self.e2 = PrUp(m, 2 * fs, 2)
        self.e3 = PrUp(m, 4 * fs, 1)
        self.e4 = PrUp(m, 8 * fs, 0)
        self.u5 = Up(m, 8 * fs)
        self.u4 = Up(8 * fs, 4 * fs)
        self.u3 = Up(4 * fs, 2 * fs)
        self.u2 = Up(2 * fs, fs)
        self.out = nn.Conv3d(fs, k, 1)

    def grid(self, z):
        return z.transpose(1, 2).unflatten(2, (self.g, self.g, self.g))

    def forward(self, x):
        z, hidden = self.vit(x)
        e1 = self.e1(x)
        e2 = self.e2(self.grid(hidden[3]))
        e3 = self.e3(self.grid(hidden[6]))
        e4 = self.e4(self.grid(hidden[9]))
        t = self.u5(self.grid(z), e4)
        t = self.u2(self.u3(self.u4(t, e3), e2), e1)
        return self.out(t)
