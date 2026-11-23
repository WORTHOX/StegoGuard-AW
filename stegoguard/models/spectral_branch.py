"""Spectral branch capturing 2D FFT radial spectrum and high-frequency residuals."""

import torch
from torch import Tensor, nn


class SpectralBranch(nn.Module):
    """Spectral frequency branch processing 2D FFT and high-pass residual stats."""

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
        """Computes centered log-magnitude 2D FFT spectrum."""
        fft = torch.fft.fft2(x)
        fft_shift = torch.fft.fftshift(fft, dim=(-2, -1))
        return torch.log1p(torch.abs(fft_shift))

    def _extract_frequency_stats(self, x: Tensor) -> Tensor:
        """Computes high-frequency spatial gradient statistics."""
        diff_h = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1])
        diff_v = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :])
        mean_h = diff_h.mean(dim=(-3, -2, -1), keepdim=True).flatten(1)
        mean_v = diff_v.mean(dim=(-3, -2, -1), keepdim=True).flatten(1)
        std_h = diff_h.std(dim=(-3, -2, -1), keepdim=True).flatten(1)
        std_v = diff_v.std(dim=(-3, -2, -1), keepdim=True).flatten(1)
        return torch.cat([mean_h, mean_v, std_h, std_v], dim=1)

    def forward(self, x: Tensor) -> Tensor:
        spec = self._extract_fft_spectrum(x)
        feat = self.conv(spec).flatten(1)
        stats = self._extract_frequency_stats(x)
        return self.fc(torch.cat([feat, stats], dim=1))
