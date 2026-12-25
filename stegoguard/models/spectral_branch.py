"""Spectral branch capturing 2D FFT log-magnitude spectrum and gradient stats."""

import torch
from torch import Tensor, nn


class SpectralBranch(nn.Module):
    """Frequency branch processing centered 2D FFT log-magnitude and spatial gradient stats."""

    def __init__(self, in_channels: int = 3, out_dim: int = 128) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 4 * 4 + 4, out_dim),
            nn.LayerNorm(out_dim),
            nn.ReLU(inplace=True),
        )

    def _extract_fft_spectrum(self, x: Tensor) -> Tensor:
        fft = torch.fft.fft2(x)
        return torch.log1p(torch.abs(torch.fft.fftshift(fft, dim=(-2, -1))))

    def _extract_frequency_stats(self, x: Tensor) -> Tensor:
        diff_h = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        diff_v = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        return torch.cat(
            [
                diff_h.mean(dim=(-3, -2, -1), keepdim=True).flatten(1),
                diff_v.mean(dim=(-3, -2, -1), keepdim=True).flatten(1),
                diff_h.std(dim=(-3, -2, -1), keepdim=True).flatten(1),
                diff_v.std(dim=(-3, -2, -1), keepdim=True).flatten(1),
            ],
            dim=1,
        )

    def forward(self, x: Tensor) -> Tensor:
        feat = self.conv(self._extract_fft_spectrum(x)).flatten(1)
        return self.fc(torch.cat([feat, self._extract_frequency_stats(x)], dim=1))
