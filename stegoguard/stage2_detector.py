"""Stage 2: Dual-Stream Deep Steganalysis Detector with Calibration & OOD Gating."""

import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from stegoguard.models.baseline_srnet import SRNet
from stegoguard.models.spectral_branch import SpectralBranch


@dataclass(frozen=True, slots=True)
class DetectionResult:
    """Stage 2 model prediction, calibrated probability, and OOD assessment."""

    prob_stego: float
    energy_score: float
    is_ood: bool
    latency_ms: float


class DualStreamStegoNet(nn.Module):
    """Dual-stream fusion architecture (SRNet spatial + FFT/spectral branch)."""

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
        z_spat = self.spatial.forward_features(x)
        z_spec = self.spectral(x)
        return self.fusion(torch.cat([z_spat, z_spec], dim=1))


class Stage2Detector:
    """Inference engine with temperature scaling calibration and energy-based OOD gating."""

    def __init__(
        self,
        model: DualStreamStegoNet | None = None,
        weights_path: Path | str | None = None,
        temperature: float = 1.2,
        ood_threshold: float = -0.5,
        device: str | None = None,
    ) -> None:
        dev = device or (
            "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.device = torch.device(dev)
        self.model = model or DualStreamStegoNet()
        if weights_path and Path(weights_path).is_file():
            ckpt = torch.load(weights_path, map_location=self.device)
            if isinstance(ckpt, dict) and "model" in ckpt:
                self.model.load_state_dict(ckpt["model"])
                self.temperature = float(ckpt.get("temperature", temperature))
                self.ood_threshold = float(ckpt.get("ood_threshold", ood_threshold))
            elif isinstance(ckpt, dict):
                self.model.load_state_dict(ckpt)
        self.model.to(self.device).eval()
        self.temperature = max(1e-3, temperature)
        self.ood_threshold = ood_threshold

    def predict(self, image_tensor: Tensor) -> DetectionResult:
        """Inference returning calibrated probability, energy OOD score, and latency."""
        t0 = time.perf_counter()
        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)
        x = image_tensor.to(self.device, dtype=torch.float32)

        with torch.no_grad():
            logits = self.model(x)
            scaled_logits = logits / self.temperature
            probs = torch.softmax(scaled_logits, dim=-1)
            prob_stego = float(probs[0, 1].item())
            # Energy E(x) = -T * logsumexp(logits / T)
            energy = float((-self.temperature * torch.logsumexp(scaled_logits, dim=-1)[0]).item())

        is_ood = energy > self.ood_threshold
        latency = (time.perf_counter() - t0) * 1000.0
        return DetectionResult(prob_stego=prob_stego, energy_score=energy, is_ood=is_ood, latency_ms=latency)
