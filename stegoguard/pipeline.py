"""Active-Warden Security Policy Orchestrator supporting strict and tiered modes."""

import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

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
    format: str = ""
    width: int = 0
    height: int = 0
    stage0_latency_ms: float = 0.0
    stage1_latency_ms: float = 0.0
    stage2_latency_ms: float = 0.0
    stage3_latency_ms: float = 0.0
    energy_score: float | None = None
    pooled_p_value: float = 1.0
    pooled_sample_count: int = 0
    pooled_median_score: float = 0.0
    policy_mode: str = "strict"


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

    def model_label(self) -> str:
        """Returns a concise human-readable label for the active Stage 2 detector."""
        names = {"srm_cnn": "CompactSRMNet", "srnet": "SRNet", "dual_stream": "DualStreamStegoNet"}
        name = names.get(self.detector.model_type, self.detector.model_type)
        params = sum(p.numel() for p in self.detector.model.parameters() if p.requires_grad)
        p_str = f"{params / 1e6:.2f}M" if params >= 1_000_000 else f"{params / 1e3:.1f}k"
        cal = "Calibrated" if self.detector.checkpoint_loaded else "Uncalibrated"
        return f"{name} · {p_str} params · {cal}"

    def _blocked(
        self,
        t0: float,
        s0_ok: bool,
        s1_flag: bool,
        findings: list[str],
        mode: str,
        fmt: str = "",
        w: int = 0,
        h: int = 0,
        s0_ms: float = 0.0,
        s1_ms: float = 0.0,
        edge_map: list[list[float]] | None = None,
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
            format=fmt,
            width=w,
            height=h,
            stage0_latency_ms=s0_ms,
            stage1_latency_ms=s1_ms,
            policy_mode=mode,
        )

    def inspect(
        self,
        target: Path | str | bytes,
        sender_id: str = "default_sender",
        policy_mode: Literal["strict", "tiered"] | None = None,
    ) -> PipelineDecision:
        """Inspects image through Stages 0-4 with fail-closed decoding."""
        t0 = time.perf_counter()
        mode = policy_mode if policy_mode in ("strict", "tiered") else self.config.policy_mode
        raw = Path(target).read_bytes() if isinstance(target, (str, Path)) else target

        ts0 = time.perf_counter()
        s0 = check_preflight(raw, self.config)
        s0_ms = (time.perf_counter() - ts0) * 1000.0
        if not s0.ok:
            return self._blocked(t0, False, False, [f"Stage 0 failure: {s0.reason}"], mode, s0.format, s0.width, s0.height, s0_ms)

        s1 = inspect_structural(raw, self.config)
        findings = list(s1.findings)
        if s1.flagged:
            return self._blocked(t0, True, True, findings, mode, s0.format, s0.width, s0.height, s0_ms, s1.latency_ms)

        with safe_max_pixels(self.config.max_pixels):
            try:
                with Image.open(io.BytesIO(raw)) as img:
                    decoded = ImageOps.exif_transpose(img).convert("RGB")
            except (OSError, ValueError, Image.DecompressionBombError) as e:
                return self._blocked(
                    t0, True, False, [f"Image decode failure: {e}"], mode, s0.format, s0.width, s0.height, s0_ms, s1.latency_ms
                )

        s2 = self.detector.predict(self.to_tensor(decoded).unsqueeze(0))
        pooled = self.pooled_monitor.record(sender_id, s2.prob_stego)
        if pooled.alert and pooled.reason:
            findings.append(f"Stage 4 alert: {pooled.reason}")

        edge_map: list[list[float]] | None = None
        if mode == "strict":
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
                stage2_ran=True,
                format=s0.format,
                width=s0.width,
                height=s0.height,
                stage0_latency_ms=s0_ms,
                stage1_latency_ms=s1.latency_ms,
                stage2_latency_ms=s2.latency_ms,
                energy_score=s2.energy_score,
                pooled_p_value=pooled.p_value,
                pooled_sample_count=pooled.sample_count,
                pooled_median_score=pooled.median_score,
                policy_mode=mode,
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
            stage2_ran=True,
            format=s0.format,
            width=s0.width,
            height=s0.height,
            stage0_latency_ms=s0_ms,
            stage1_latency_ms=s1.latency_ms,
            stage2_latency_ms=s2.latency_ms,
            stage3_latency_ms=cdr.latency_ms,
            energy_score=s2.energy_score,
            pooled_p_value=pooled.p_value,
            pooled_sample_count=pooled.sample_count,
            pooled_median_score=pooled.median_score,
            policy_mode=mode,
        )
