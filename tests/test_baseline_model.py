"""Smoke test for baseline SRNet model architecture."""

import torch

from stegoguard.models.baseline_srnet import SRNet


def test_srnet_forward_rgb() -> None:
    model = SRNet(in_channels=3, num_classes=2)
    model.eval()
    dummy = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (2, 2)
    assert not torch.isnan(out).any()


def test_srnet_forward_grayscale() -> None:
    model = SRNet(in_channels=1, num_classes=2)
    model.eval()
    dummy = torch.randn(1, 1, 256, 256)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape == (1, 2)
