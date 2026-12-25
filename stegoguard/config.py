"""Single source of truth configuration for StegoGuard-AW."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class StegoGuardConfig:
    """System-wide configuration parameters."""

    # Stage 0: Sandboxed Pre-Flight
    max_file_mb: int = 20
    max_pixels: int = 25_000_000
    img_size: int = 256

    # Stage 1: Deterministic Structural Gate
    entropy_threshold: float = 7.5
    min_chunk_bytes_for_entropy: int = 4096

    # Stage 2: SRM / DL & OOD Gate
    tau_low: float = 0.25
    tau_high: float = 0.85
    ood_energy_percentile: float = 95.0

    # Stage 3: Active-Warden CDR
    min_ssim: float = 0.97
    min_psnr_db: float = 36.0
    cdr_micro_rescale: float = 0.98
    cdr_jpeg_qf: int = 92

    # Stage 4 & Serving Policy
    policy_mode: Literal["strict", "tiered"] = "strict"
    max_senders: int = 1000
    rate_limit_per_min: int = 60

    # Global Reproducibility
    seed: int = 42


DEFAULT_CONFIG = StegoGuardConfig()
