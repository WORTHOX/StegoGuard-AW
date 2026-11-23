"""Tests for Stage 2 Dual-Stream model, inference, calibration, and OOD gating."""

from pathlib import Path

import torch

from stegoguard.models.spectral_branch import SpectralBranch
from stegoguard.stage2_detector import DetectionResult, DualStreamStegoNet, Stage2Detector


def test_spectral_branch_forward() -> None:
    branch = SpectralBranch(in_channels=3, out_dim=128)
    branch.eval()
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        out = branch(x)
    assert out.shape == (2, 128)
    assert not torch.isnan(out).any()


def test_dual_stream_model_forward() -> None:
    model = DualStreamStegoNet(in_channels=3, num_classes=2)
    model.eval()
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 2)


def test_stage2_detector_predict_bounds() -> None:
    ckpt = Path("checkpoints/stegoguard_stage2.pt")
    weights = ckpt if ckpt.is_file() else None
    detector = Stage2Detector(weights_path=weights)
    x = torch.randn(3, 256, 256)
    res = detector.predict(x)
    assert isinstance(res, DetectionResult)
    assert 0.0 <= res.prob_stego <= 1.0
    assert isinstance(res.energy_score, float)
    assert isinstance(res.is_ood, bool)
    assert res.latency_ms > 0.0


def test_stage2_ood_trigger() -> None:
    # High OOD threshold guarantees False; low OOD threshold guarantees True
    detector_in = Stage2Detector(ood_threshold=100.0)
    detector_out = Stage2Detector(ood_threshold=-100.0)
    x = torch.randn(3, 256, 256)
    assert detector_in.predict(x).is_ood is False
    assert detector_out.predict(x).is_ood is True
