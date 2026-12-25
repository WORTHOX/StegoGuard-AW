"""Active-Warden Security Policy Orchestrator supporting strict and tiered modes."""

import io
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from torchvision import transforms

from stegoguard.config import DEFAULT_CONFIG, StegoGuardConfig
from stegoguard.stage0_preflight import check_preflight, safe_max_pixels
from stegoguard.stage1_structural import inspect_structural
from stegoguard.stage2_detector import DEFAULT_CHECKPOINT, Stage2Detector
from stegoguard.stage3_cdr import sanitize_image
from stegoguard.stage4_pooled import PooledMonitor
from stegoguard.stego_utils import detect_image_mime


@dataclass(frozen=True, slots=True)
class PipelineDecision:
    """End-to-end security verdict, telemetry, and remediation artifact."""

    tier: str  # TIER_1_CLEAN | TIER_2_SANITIZED_CDR | TIER_3_BLOCKED
    action: str  # ALLOW | SANITIZE | QUARANTINE
    stage0_ok: bool
    stage1_flagged: bool
    prob_stego: float
    is_ood: bool
    sanitized_bytes: bytes | None
    sanitized_mime: str | None
    ssim: float | None
    psnr: float | None
    pooled_alert: bool
    findings: tuple[str, ...]
    latency_ms: float
    edge_map: list[list[float]] | None = None
    edge_map_label: str = "Pixel Edge Map"
    stage2_ran: bool = True


def _make_pixel_edge_map(img: Image.Image) -> list[list[float]]:
    """Computes a lightweight 16x16 grayscale gradient Pixel Edge Map (not Grad-CAM)."""
    arr = np.array(img.convert("L").resize((64, 64)), dtype=float)
    grad = np.pad(np.abs(np.diff(arr, axis=0)), ((0, 1), (0, 0))) + np.pad(
        np.abs(np.diff(arr, axis=1)), ((0, 0), (0, 1))
    )
    down = grad.reshape(16, 4, 16, 4).mean(axis=(1, 3))
    denom = max(1e-5, float(down.max() - down.min()))
    return ((down - down.min()) / denom).round(3).tolist()


class StegoGuardPipeline:
    """Defense-in-depth pipeline coordinating Stages 0-4 with single pixel decode."""

    def __init__(
        self,
        config: StegoGuardConfig = DEFAULT_CONFIG,
        detector: Stage2Detector | None = None,
        pooled_monitor: PooledMonitor | None = None,
    ) -> None:
        self.config = config
        self.detector = detector or Stage2Detector(
            weights_path=DEFAULT_CHECKPOINT if DEFAULT_CHECKPOINT.is_file() else None
        )
        if pooled_monitor is not None:
            self.pooled_monitor = pooled_monitor
        else:
            self.pooled_monitor = PooledMonitor(
                max_senders=config.max_senders,
                baseline_scores=self.detector.val_clean_scores or None,
            )
        self.to_tensor = transforms.Compose(
            [transforms.Resize((config.img_size, config.img_size)), transforms.ToTensor()]
        )

    def _blocked(
        self, t0: float, s0_ok: bool, s1_flag: bool, findings: list[str], edge_map: list[list[float]] | None = None
    ) -> PipelineDecision:
        return PipelineDecision(
            "TIER_3_BLOCKED",
            "QUARANTINE",
            s0_ok,
            s1_flag,
            0.0,
            False,
            None,
            None,
            None,
            None,
            False,
            tuple(findings),
            (time.perf_counter() - t0) * 1000.0,
            edge_map=edge_map,
            stage2_ran=False,
        )

    def inspect(self, target: Path | str | bytes, sender_id: str = "default_sender") -> PipelineDecision:
        """Inspects image through Stages 0-4 with fail-closed decoding."""
        t0 = time.perf_counter()
        raw = Path(target).read_bytes() if isinstance(target, (str, Path)) else target

        s0 = check_preflight(raw, self.config)
        if not s0.ok:
            return self._blocked(t0, False, False, [f"Stage 0 failure: {s0.reason}"])

        s1 = inspect_structural(raw, self.config)
        findings = list(s1.findings)
        if s1.flagged:
            return self._blocked(t0, True, True, findings)

        with safe_max_pixels(self.config.max_pixels):
            try:
                with Image.open(io.BytesIO(raw)) as img:
                    decoded = ImageOps.exif_transpose(img).convert("RGB")
            except (OSError, ValueError, Image.DecompressionBombError) as e:
                return self._blocked(t0, True, False, [f"Image decode failure: {e}"])

        s2 = self.detector.predict(self.to_tensor(decoded).unsqueeze(0))
        pooled = self.pooled_monitor.record(sender_id, s2.prob_stego)
        if pooled.alert and pooled.reason:
            findings.append(f"Stage 4 alert: {pooled.reason}")

        edge_map: list[list[float]] | None = None
        if self.config.policy_mode == "strict":
            tier, action, cdr_mode = "TIER_2_SANITIZED_CDR", "SANITIZE", "active_warden"
            if pooled.alert or (s2.prob_stego >= self.config.tau_high and not s2.is_ood):
                edge_map = _make_pixel_edge_map(decoded)
        elif s2.prob_stego >= self.config.tau_high and not s2.is_ood:
            return PipelineDecision(
                "TIER_3_BLOCKED",
                "QUARANTINE",
                True,
                False,
                s2.prob_stego,
                s2.is_ood,
                None,
                None,
                None,
                None,
                pooled.alert,
                tuple(findings),
                (time.perf_counter() - t0) * 1000.0,
                edge_map=_make_pixel_edge_map(decoded),
            )
        elif s2.prob_stego >= self.config.tau_low or s2.is_ood:
            tier, action, cdr_mode = "TIER_2_SANITIZED_CDR", "SANITIZE", "active_warden"
        else:
            tier, action, cdr_mode = "TIER_1_CLEAN", "ALLOW", "lossless_strip"

        cdr = sanitize_image(decoded, mode=cdr_mode, fmt=s0.format, config=self.config)
        return PipelineDecision(
            tier,
            action,
            True,
            False,
            s2.prob_stego,
            s2.is_ood,
            cdr.sanitized_bytes,
            detect_image_mime(cdr.sanitized_bytes),
            cdr.ssim,
            cdr.psnr,
            pooled.alert,
            tuple(findings),
            (time.perf_counter() - t0) * 1000.0,
            edge_map=edge_map,
        )
