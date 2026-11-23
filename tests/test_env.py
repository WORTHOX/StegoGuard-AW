"""Environment and dependency verification smoke test."""

import torch
import torchvision


def test_environment_and_device() -> None:
    assert torch.__version__ is not None
    assert torchvision.__version__ is not None
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    t = torch.tensor([1.0, 2.0]).to(device)
    assert t.device.type in ("mps", "cuda", "cpu")
