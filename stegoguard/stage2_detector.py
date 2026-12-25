"""Stage 2: Calibrated Steganalysis Detector with Energy-Based OOD Gating."""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from stegoguard.models.baseline_srnet import SRNet
from stegoguard.models.spectral_branch import SpectralBranch
from stegoguard.models.srm_cnn import CompactSRMNet

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "stegoguard_stage2.pt"


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Stage 2 model prediction, calibrated probability, and OOD assessment."""

    prob_stego: float
    energy_score: float
    is_ood: bool
    latency_ms: float


class DualStreamStegoNet(nn.Module):
    """Dual-stream fusion architecture (SRNet spatial + 2D FFT spectral branch)."""

    def __init__(self, in_channels: int = 3, num_classes: int = 2) -> None:
        super().__init__()
        self.spatial = SRNet(in_channels=in_channels, num_classes=num_classes)
        self.spectral = SpectralBranch(in_channels=in_channels, out_dim=128)
        self.fusion = nn.Sequential(
            nn.Linear(512 + 128, 128),
            nn.LayerNorm(128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.1),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.fusion(torch.cat([self.spatial.forward_features(x), self.spectral(x)], dim=1))


def _build_model(model_type: str) -> nn.Module:
    if model_type == "srm_cnn":
        return CompactSRMNet()
    if model_type == "srnet":
        return SRNet()
    return DualStreamStegoNet()


def _infer_model_type(state_dict: dict[str, Any]) -> str:
    keys = state_dict.keys()
    if any(k.startswith("srm.") for k in keys):
        return "srm_cnn"
    if any(k.startswith("spatial.") for k in keys):
        return "dual_stream"
    return "srnet"


class Stage2Detector:
    """Inference engine preserving checkpoint calibration, OOD threshold, and provenance."""

    def __init__(
        self,
        model: nn.Module | None = None,
        weights_path: Path | str | None = None,
        temperature: float = 1.2,
        ood_threshold: float = -0.5,
        device: str | None = None,
        input_scale: float = 255.0,
    ) -> None:
        dev = device or (
            "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.device = torch.device(dev)
        self.temperature = temperature
        self.ood_threshold = ood_threshold
        self.input_scale = input_scale
        self.model_type = "srm_cnn" if model is None else type(model).__name__.lower()
        self.val_clean_scores: list[float] = []
        self.dataset_sha256: str = ""
        self.checkpoint_loaded = False

        if weights_path and Path(weights_path).is_file():
            ckpt = torch.load(Path(weights_path), map_location=self.device, weights_only=True)
            if isinstance(ckpt, dict) and "model" in ckpt:
                sd = ckpt["model"]
                self.model_type = str(ckpt.get("model_type") or _infer_model_type(sd))
                self.temperature = float(ckpt.get("temperature", self.temperature))
                self.ood_threshold = float(ckpt.get("ood_threshold", self.ood_threshold))
                self.input_scale = float(ckpt.get("input_scale", 255.0 if self.model_type == "srm_cnn" else 1.0))
                self.val_clean_scores = [float(s) for s in ckpt.get("val_clean_scores", [])]
                self.dataset_sha256 = str(ckpt.get("dataset_sha256", ""))
            else:
                sd = ckpt
                self.model_type = _infer_model_type(sd)
                self.input_scale = 255.0 if self.model_type == "srm_cnn" else 1.0
            self.model = model if model is not None else _build_model(self.model_type)
            self.model.load_state_dict(sd)
            self.checkpoint_loaded = True
        else:
            self.model = model if model is not None else CompactSRMNet()

        self.temperature = max(1e-3, self.temperature)
        self.model.to(self.device).eval()

    def predict(self, image_tensor: Tensor) -> DetectionResult:
        """Runs calibrated inference on a [0, 1] RGB tensor, returning prob, energy, and OOD."""
        t0 = time.perf_counter()
        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)
        x = image_tensor.to(self.device, dtype=torch.float32) * self.input_scale

        with torch.no_grad():
            scaled_logits = self.model(x) / self.temperature
            prob_stego = float(torch.softmax(scaled_logits, dim=-1)[0, 1].item())
            energy = float((-self.temperature * torch.logsumexp(scaled_logits, dim=-1)[0]).item())

        return DetectionResult(
            prob_stego=prob_stego,
            energy_score=energy,
            is_ood=energy > self.ood_threshold,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
