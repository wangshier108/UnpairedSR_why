import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mixed_ops import MixedOp1D, MixedOpChannelWise


def conv3x3(in_channels, out_channels, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = conv3x3(channels, channels)
        self.in1 = nn.InstanceNorm2d(channels, affine=True)
        self.conv2 = conv3x3(channels, channels)
        self.in2 = nn.InstanceNorm2d(channels, affine=True)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.in1(out)
        out = self.act(out)
        out = self.conv2(out)
        out = self.in2(out)
        return self.act(out + identity)


class SharedEncoder(nn.Module):
    def __init__(self, in_ch: int = 3, base_ch: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, base_ch, kernel_size=7, stride=1, padding=3, bias=False)
        self.in1 = nn.InstanceNorm2d(base_ch, affine=True)
        self.rb1 = nn.Sequential(*[ResBlock(base_ch) for _ in range(3)])

        self.conv2 = conv3x3(base_ch, base_ch * 2, stride=2)
        self.in2 = nn.InstanceNorm2d(base_ch * 2, affine=True)
        self.rb2 = nn.Sequential(*[ResBlock(base_ch * 2) for _ in range(3)])

        self.conv3 = conv3x3(base_ch * 2, base_ch * 4, stride=2)
        self.in3 = nn.InstanceNorm2d(base_ch * 4, affine=True)
        self.rb3 = nn.Sequential(*[ResBlock(base_ch * 4) for _ in range(3)])

        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.in1(x)
        x = self.act(x)
        x = self.rb1(x)

        x = self.conv2(x)
        x = self.in2(x)
        x = self.act(x)
        x = self.rb2(x)

        x = self.conv3(x)
        x = self.in3(x)
        x = self.act(x)
        x = self.rb3(x)
        return x


class BlurHead(nn.Module):
    def __init__(self, feat_ch: int = 256, ks_choices: List[int] = [7, 15, 25]):
        super().__init__()
        self.ks_choices = ks_choices
        self.max_k = max(ks_choices)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(feat_ch, 128)
        self.fc2 = nn.Linear(128, self.max_k * self.max_k)
        self.act = nn.ReLU(inplace=True)
        self.mixed_ks = MixedOp1D(num_choices=len(ks_choices))

    def forward(self, feat):
        b, c, _, _ = feat.shape
        x = self.gap(feat).view(b, c)
        x = self.act(self.fc1(x))
        base = self.fc2(x).view(b, 1, self.max_k, self.max_k)

        kernels = []
        for ks in self.ks_choices:
            if ks == self.max_k:
                k = base
            else:
                off = (self.max_k - ks) // 2
                k_center = base[:, :, off:off + ks, off:off + ks]
                pad = (off, self.max_k - ks - off, off, self.max_k - ks - off)
                k = F.pad(k_center, pad)
            kernels.append(k)

        stack = torch.stack(kernels, dim=0)
        stack_flat = stack.view(len(self.ks_choices), -1)
        mixed = self.mixed_ks(stack_flat).view(b, 1, self.max_k, self.max_k)
        mixed = F.softmax(mixed.view(b, -1), dim=-1).view_as(mixed)
        return mixed


class NoiseHead(nn.Module):
    def __init__(self, feat_ch: int = 256, num_scales: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(feat_ch, 64, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(64, 32, kernel_size=3, stride=1, padding=1)
        self.conv_out = nn.Conv2d(32, 2, kernel_size=1, stride=1, padding=0)
        self.act = nn.LeakyReLU(0.1, inplace=True)
        self.softplus = nn.Softplus()
        self.mixed_scale = MixedOpChannelWise(num_channels=2, num_choices=num_scales)
        scales = torch.linspace(0.0, 0.07, steps=num_scales)
        self.register_buffer("scale_values", scales)

    def forward(self, feat, hr_size):
        b, _, _, _ = feat.shape
        h, w = hr_size

        x = self.conv1(feat)
        x = self.act(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        x = self.conv2(x)
        x = self.act(x)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

        x = self.conv_out(x)
        x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
        x = self.softplus(x)

        values = torch.stack([self.scale_values, self.scale_values], dim=0)
        scales = self.mixed_scale(values)
        sigma = torch.clamp(x[:, 0:1] * scales[0], 0.0, 0.06)
        mu = torch.clamp(x[:, 1:2] * scales[1], 0.0, 0.12)
        return sigma, mu


class CompressionHead(nn.Module):
    def __init__(self, feat_ch: int = 256, qf_table: List[int] = None):
        super().__init__()
        if qf_table is None:
            qf_table = list(range(50, 100, 10))
        self.qf_table = qf_table
        self.num_qf = len(qf_table)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(feat_ch, self.num_qf)
        self.mixed_qf = MixedOp1D(num_choices=self.num_qf)
        self.register_buffer("qf_values", torch.tensor(qf_table, dtype=torch.float32))

    def forward(self, feat):
        b, c, _, _ = feat.shape
        x = self.gap(feat).view(b, c)
        logits = self.fc(x)
        weights = torch.softmax(logits, dim=-1)
        avg_w = weights.mean(dim=0)
        qf = (avg_w * self.qf_values).sum()
        return qf


class DifferentiableDegradation(nn.Module):
    def __init__(self, max_kernel_size: int, scale: int = 4):
        super().__init__()
        self.max_kernel_size = max_kernel_size
        self.scale = int(scale)

    def forward(self, hr, kernel, sigma, mu, qf):
        b, c, h, w = hr.shape
        pad = self.max_kernel_size // 2
        hr_pad = F.pad(hr, (pad, pad, pad, pad), mode="reflect")
        kernel = kernel.repeat(1, c, 1, 1)
        kernel = kernel.view(b * c, 1, self.max_kernel_size, self.max_kernel_size)
        hr_reshaped = hr_pad.view(1, b * c, h + 2 * pad, w + 2 * pad)
        # blur + downsample in one conv with stride=scale
        lr_blur = F.conv2d(hr_reshaped, kernel, stride=self.scale, groups=b * c)
        lr_h, lr_w = h // self.scale, w // self.scale
        lr_blur = lr_blur.view(b, c, lr_h, lr_w)

        eps = torch.randn_like(lr_blur)
        lr_noisy = lr_blur + mu * lr_blur + sigma * eps
        lr_noisy = torch.clamp(lr_noisy, 0.0, 1.0)

        qf_norm = 1.0 - (qf - 50.0) / (95.0 - 50.0 + 1e-6)
        step = 1.0 / (1.0 + 50.0 * qf_norm)
        x = lr_noisy / step
        x = x - torch.sin(2 * math.pi * x) / (2 * math.pi)
        lr_compressed = torch.clamp(x * step, 0.0, 1.0)
        return lr_compressed


class DegradationGenerator(nn.Module):
    def __init__(self, in_ch: int = 3, base_ch: int = 64, ks_choices: List[int] = None, qf_table: List[int] = None, scale: int = 4):
        super().__init__()
        if ks_choices is None:
            ks_choices = [7, 15, 25]
        self.encoder = SharedEncoder(in_ch=in_ch, base_ch=base_ch)
        self.blur_head = BlurHead(feat_ch=base_ch * 4, ks_choices=ks_choices)
        self.noise_head = NoiseHead(feat_ch=base_ch * 4)
        self.comp_head = CompressionHead(feat_ch=base_ch * 4, qf_table=qf_table)
        self.degradation = DifferentiableDegradation(max_kernel_size=max(ks_choices), scale=scale)

    def forward(self, hr):
        feat = self.encoder(hr)
        kernel = self.blur_head(feat)
        # predict noise at LR resolution
        lr_h, lr_w = hr.shape[-2] // self.degradation.scale, hr.shape[-1] // self.degradation.scale
        sigma, mu = self.noise_head(feat, hr_size=(lr_h, lr_w))
        qf = self.comp_head(feat)
        lr = self.degradation(hr, kernel, sigma, mu, qf)
        return lr, kernel, sigma, mu, qf


class PatchDiscriminator(nn.Module):
    """简单 PatchGAN 判别器，用于退化与 SR 的 GAN loss."""

    def __init__(self, in_ch: int = 3, base_ch: int = 64, num_layers: int = 3):
        super().__init__()
        layers = []
        ch = base_ch
        layers += [
            nn.Conv2d(in_ch, ch, 5, 2, 2),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        for _ in range(1, num_layers):
            layers += [
                nn.Conv2d(ch, ch * 2, 5, 2, 2),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            ch *= 2
        layers += [nn.Conv2d(ch, 1, 3, 1, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
