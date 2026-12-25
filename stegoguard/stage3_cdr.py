"""Stage 3: Active-Warden Content Disarm & Reconstruction (CDR).

Residual limits: randomized 2-LSB disruption + optional micro-rescale + canonical
re-encoding neutralizes metadata, trailing bytes, bit-planes 0-1, and fragile DCT
embeddings while targeting SSIM >= 0.97 / PSNR >= 36 dB. Heavy ECC, spread-spectrum,
palette reordering, or bit-plane >= 2 payloads lie beyond lossless visual budgets.
"""

import io
import secrets
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

from stegoguard.config import DEFAULT_CONFIG, StegoGuardConfig
from stegoguard.stage0_preflight import safe_max_pixels


@dataclass(frozen=True, slots=True)
class CDRResult:
    """CDR sanitization result holding canonical output bytes and post-encode fidelity."""

    sanitized_bytes: bytes
    ssim: float
    psnr: float
    latency_ms: float


def _active_sanitize(img: Image.Image, config: StegoGuardConfig) -> np.ndarray:
    """Applies micro-rescale (if enabled) plus OS-CSPRNG 2-LSB perturbation."""
    work = img
    scale = config.cdr_micro_rescale
    if 0.5 < scale < 1.0:
        w, h = img.size
        sw, sh = max(1, round(w * scale)), max(1, round(h * scale))
        work = img.resize((sw, sh), Image.Resampling.LANCZOS).resize((w, h), Image.Resampling.LANCZOS)
    arr = np.array(work, dtype=np.uint8)
    seed = int.from_bytes(secrets.token_bytes(16), "big")
    noise = np.random.default_rng(seed).integers(0, 4, size=arr.shape, dtype=np.uint8)
    return (arr & 0xFC) | noise


def _measure_fidelity(orig_arr: np.ndarray, out_arr: np.ndarray) -> tuple[float, float]:
    ssim_val = float(ssim_fn(orig_arr, out_arr, channel_axis=2, data_range=255))
    mse = float(np.mean((orig_arr.astype(np.float64) - out_arr.astype(np.float64)) ** 2))
    psnr_val = 100.0 if mse == 0.0 else float(psnr_fn(orig_arr, out_arr, data_range=255))
    return ssim_val, psnr_val


def sanitize_image(
    target: Path | str | bytes | Image.Image,
    mode: str = "active_warden",
    fmt: str = "PNG",
    config: StegoGuardConfig = DEFAULT_CONFIG,
) -> CDRResult:
    """Strips container metadata and disarms bit-planes 0-1 using CSPRNG entropy."""
    t0 = time.perf_counter()
    with safe_max_pixels(config.max_pixels):
        if isinstance(target, Image.Image):
            orig_img = ImageOps.exif_transpose(target).convert("RGB")
        else:
            raw = Path(target).read_bytes() if isinstance(target, (str, Path)) else target
            with Image.open(io.BytesIO(raw)) as img:
                orig_img = ImageOps.exif_transpose(img).convert("RGB")

        orig_arr = np.array(orig_img, dtype=np.uint8)
        san_arr = orig_arr.copy() if mode == "lossless_strip" else _active_sanitize(orig_img, config)

        out_fmt = fmt.upper()
        buf = io.BytesIO()
        save_kwargs = {"quality": config.cdr_jpeg_qf, "optimize": False} if out_fmt == "JPEG" else {}
        Image.fromarray(san_arr).save(buf, format=out_fmt, **save_kwargs)
        san_bytes = buf.getvalue()

        if out_fmt == "JPEG":
            with Image.open(io.BytesIO(san_bytes)) as dec:
                eval_arr = np.array(dec.convert("RGB"), dtype=np.uint8)
        else:
            eval_arr = san_arr

    ssim_val, psnr_val = _measure_fidelity(orig_arr, eval_arr)
    return CDRResult(
        sanitized_bytes=san_bytes,
        ssim=ssim_val,
        psnr=psnr_val,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
    )
