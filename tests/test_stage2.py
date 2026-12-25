"""Regression tests for Stage 2 models, checkpoint calibration round-trip, and OOD gating."""

from pathlib import Path

import torch

from stegoguard.models.spectral_branch import SpectralBranch
from stegoguard.models.srm_cnn import CompactSRMNet
from stegoguard.stage2_detector import DetectionResult, DualStreamStegoNet, Stage2Detector


def test_compact_srm_cnn_param_budget_and_forward() -> None:
    model = CompactSRMNet(in_channels=3, num_classes=2).eval()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable < 200_000
    with torch.no_grad():
        out = model(torch.rand(2, 3, 256, 256) * 255.0)
    assert out.shape == (2, 2)
    assert not torch.isnan(out).any()


def test_spectral_branch_and_dual_stream_forward() -> None:
    x = torch.randn(2, 3, 256, 256)
    with torch.no_grad():
        assert SpectralBranch(3, 128).eval()(x).shape == (2, 128)
        assert DualStreamStegoNet(3, 2).eval()(x).shape == (2, 2)


def test_stage2_checkpoint_calibration_not_overwritten(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "calibrated.pt"
    base = CompactSRMNet()
    torch.save(
        {
            "model": base.state_dict(),
            "model_type": "srm_cnn",
            "input_scale": 255.0,
            "temperature": 2.35,
            "ood_threshold": -1.99,
            "val_clean_scores": [0.11, 0.14, 0.09],
            "dataset_sha256": "abc123",
        },
        ckpt_path,
    )
    det = Stage2Detector(weights_path=ckpt_path, device="cpu")
    assert det.temperature == 2.35
    assert det.ood_threshold == -1.99
    assert det.input_scale == 255.0
    assert det.val_clean_scores == [0.11, 0.14, 0.09]
    assert det.dataset_sha256 == "abc123"


def test_stage2_detector_predict_bounds_and_ood() -> None:
    det_in = Stage2Detector(ood_threshold=100.0, device="cpu")
    det_out = Stage2Detector(ood_threshold=-100.0, device="cpu")
    x = torch.rand(3, 256, 256)
    res_in = det_in.predict(x)
    assert isinstance(res_in, DetectionResult)
    assert 0.0 <= res_in.prob_stego <= 1.0
    assert res_in.is_ood is False
    assert det_out.predict(x).is_ood is True
