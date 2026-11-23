"""Three-Tier Active-Warden Security Policy Orchestrator."""

import io
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

# pyrefly: ignore[missing-import]
from torchvision import transforms

from stegoguard.config import DEFAULT_CONFIG, StegoGuardConfig
from stegoguard.stage0_preflight import check_preflight
from stegoguard.stage1_structural import inspect_structural
from stegoguard.stage2_detector import Stage2Detector
from stegoguard.stage3_cdr import sanitize_image
from stegoguard.stage4_pooled import PooledMonitor


@dataclass(frozen=True, slots=True)
class PipelineDecision:
    """Full end-to-end security report and remediation action."""

    tier: str  # TIER_1_CLEAN | TIER_2_SANITIZED_CDR | TIER_3_BLOCKED
    action: str  # ALLOW | SANITIZE | QUARANTINE
    stage0_ok: bool
    stage1_flagged: bool
    prob_stego: float
    is_ood: bool
    sanitized_bytes: bytes | None
    ssim: float | None
    psnr: float | None
    pooled_alert: bool
    findings: tuple[str, ...]
    latency_ms: float
    heatmap: list[list[float]] | None = None


def _make_residual_heatmap(raw_bytes: bytes) -> list[list[float]] | None:
    """Extracts lightweight 16x16 gradient residual heatmap for Tier 3 SOC triage."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            arr = np.array(img.convert("L").resize((64, 64)), dtype=float)
            grad = np.pad(np.abs(np.diff(arr, axis=0)), ((0, 1), (0, 0))) + np.pad(
                np.abs(np.diff(arr, axis=1)), ((0, 0), (0, 1))
            )
            down = grad.reshape(16, 4, 16, 4).mean(axis=(1, 3))
            norm = (down - down.min()) / max(1e-5, down.max() - down.min())
            return norm.round(3).tolist()
    except (ValueError, OSError):
        return None


class StegoGuardPipeline:
    """Defense-in-depth pipeline coordinating Stages 0-4."""

    def __init__(
        self,
        config: StegoGuardConfig = DEFAULT_CONFIG,
        detector: Stage2Detector | None = None,
        pooled_monitor: PooledMonitor | None = None,
    ) -> None:
        self.config = config
        ckpt = Path("checkpoints/stegoguard_stage2.pt")
        self.detector = detector or Stage2Detector(weights_path=ckpt if ckpt.is_file() else None)
        self.pooled_monitor = pooled_monitor or PooledMonitor()
        self.to_tensor = transforms.Compose([transforms.Resize((256, 256)), transforms.ToTensor()])

    def inspect(self, target: Path | str | bytes, sender_id: str = "default_sender") -> PipelineDecision:
        """Inspects image through full defense-in-depth stages."""
        t0 = time.perf_counter()
        raw = Path(target).read_bytes() if isinstance(target, (str, Path)) else target
        findings: list[str] = []

        s0 = check_preflight(raw, self.config)
        if not s0.ok:
            findings.append(f"Stage 0 failure: {s0.reason}")
            return PipelineDecision(
                "TIER_3_BLOCKED",
                "QUARANTINE",
                False,
                False,
                1.0,
                False,
                None,
                None,
                None,
                False,
                tuple(findings),
                (time.perf_counter() - t0) * 1000.0,
            )

        s1 = inspect_structural(raw, self.config)
        findings.extend(s1.findings)
        if s1.flagged:
            pooled = self.pooled_monitor.record(sender_id, 1.0)
            return PipelineDecision(
                "TIER_3_BLOCKED",
                "QUARANTINE",
                True,
                True,
                1.0,
                False,
                None,
                None,
                None,
                pooled.alert,
                tuple(findings),
                (time.perf_counter() - t0) * 1000.0,
                _make_residual_heatmap(raw),
            )

        with Image.open(io.BytesIO(raw)) as img:
            t = self.to_tensor(img.convert("RGB")).unsqueeze(0)
        s2 = self.detector.predict(t)
        pooled = self.pooled_monitor.record(sender_id, s2.prob_stego)
        if pooled.alert:
            findings.append(f"Stage 4 alert: {pooled.reason}")

        if s2.prob_stego >= self.config.tau_high and not s2.is_ood:
            tier, action, san, ssim_v, psnr_v, heatmap = (
                "TIER_3_BLOCKED",
                "QUARANTINE",
                None,
                None,
                None,
                _make_residual_heatmap(raw),
            )
        elif s2.prob_stego >= self.config.tau_low or s2.is_ood:
            tier, action, heatmap = "TIER_2_SANITIZED_CDR", "SANITIZE", None
            cdr = sanitize_image(raw, mode="active_warden", fmt=s0.format)
            san, ssim_v, psnr_v = cdr.sanitized_bytes, cdr.ssim, cdr.psnr
        else:
            tier, action, heatmap = "TIER_1_CLEAN", "ALLOW", None
            cdr = sanitize_image(raw, mode="lossless_strip", fmt=s0.format)
            san, ssim_v, psnr_v = cdr.sanitized_bytes, cdr.ssim, cdr.psnr

        return PipelineDecision(
            tier,
            action,
            True,
            False,
            s2.prob_stego,
            s2.is_ood,
            san,
            ssim_v,
            psnr_v,
            pooled.alert,
            tuple(findings),
            (time.perf_counter() - t0) * 1000.0,
            heatmap,
        )
