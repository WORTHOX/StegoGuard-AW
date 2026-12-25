"""Fixed 30-kernel SRM high-pass residual frontend and compact steganalysis CNN (<200k params)."""

from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

SRM_KERNELS_PATH = Path(__file__).resolve().parent / "srm_kernels.npy"


def load_srm_kernels() -> Tensor:
    """Loads and L1-normalizes the 30 classic 5x5 Fridrich SRM high-pass kernels."""
    raw = np.load(SRM_KERNELS_PATH).astype(np.float32)  # (30, 1, 5, 5)
    norm = np.maximum(1.0, np.sum(np.abs(raw), axis=(1, 2, 3), keepdims=True) / 2.0)
    return torch.from_numpy(raw / norm)


class SRMFilterBank(nn.Module):
    """Non-trainable per-channel SRM high-pass filter bank with TLU truncation."""

    def __init__(self, in_channels: int = 3, trunc_limit: float = 3.0) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.trunc_limit = trunc_limit
        kernels = load_srm_kernels().repeat(in_channels, 1, 1, 1)  # (30*C, 1, 5, 5)
        self.register_buffer("weight", kernels)

    def forward(self, x: Tensor) -> Tensor:
        res = nn.functional.conv2d(x, self.weight, padding=2, groups=self.in_channels)
        return torch.clamp(res, -self.trunc_limit, self.trunc_limit)


def _ds_block(in_ch: int, out_ch: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
        nn.BatchNorm2d(in_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class CompactSRMNet(nn.Module):
    """Lightweight SRM-residual CNN (~45k trainable params) built for 8 GB edge GPUs."""

    def __init__(self, in_channels: int = 3, num_classes: int = 2, trunc_limit: float = 3.0) -> None:
        super().__init__()
        self.srm = SRMFilterBank(in_channels=in_channels, trunc_limit=trunc_limit)
        srm_ch = 30 * in_channels
        self.stem = nn.Sequential(
            nn.Conv2d(srm_ch, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            _ds_block(48, 64, stride=1),
            nn.AvgPool2d(2),
            _ds_block(64, 96, stride=1),
            nn.AvgPool2d(2),
            _ds_block(96, 128, stride=1),
            nn.AvgPool2d(2),
            _ds_block(128, 128, stride=1),
        )
        self.head = nn.Sequential(
            nn.Linear(128 * 3, 64),
            nn.LayerNorm(64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(64, num_classes),
        )

    def forward_features(self, x: Tensor) -> Tensor:
        """Expects float tensors in [0, 255]; returns 384-dim residual-statistics vector."""
        feat = self.blocks(self.stem(self.srm(x)))
        mean = feat.mean(dim=(-2, -1))
        std = feat.std(dim=(-2, -1), unbiased=False)
        abs_mean = feat.abs().mean(dim=(-2, -1))
        return torch.cat([mean, std, abs_mean], dim=1)

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.forward_features(x))
