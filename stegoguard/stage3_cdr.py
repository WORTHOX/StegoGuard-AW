"""Stage 3: Perceptually Lossless Active-Warden Content Disarm & Reconstruction (CDR)."""

import io
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

from stegoguard.config import DEFAULT_CONFIG


@dataclass(frozen=True, slots=True)
class CDRResult:
    """CDR sanitization result holding sanitized bytes and fidelity metrics."""

    sanitized_bytes: bytes
    ssim: float
    psnr: float
    latency_ms: float


def sanitize_image(
    target: Path | str | bytes,
    mode: str = "active_warden",
    fmt: str = "PNG",
) -> CDRResult:
    """Sanitizes image by stripping container payloads and disarming stego noise."""
    t0 = time.perf_counter()
    Image.MAX_IMAGE_PIXELS = DEFAULT_CONFIG.max_pixels
    raw = Path(target).read_bytes() if isinstance(target, (str, Path)) else target
    with Image.open(io.BytesIO(raw)) as img:
        orig_img = img.convert("RGB")
    orig_arr = np.array(orig_img)

    if mode == "lossless_strip":
        san_arr = orig_arr.copy()
    else:
        # Active-Warden: mild Gaussian micro-denoising + LSB dithering
        blurred = orig_img.filter(ImageFilter.GaussianBlur(radius=0.25))
        arr = np.array(blurred)
        rng = np.random.default_rng(42)
        noise = rng.integers(0, 2, size=arr.shape, dtype=np.uint8)
        san_arr = (arr & 0xFE) | noise

    out_img = Image.fromarray(san_arr)
    buf = io.BytesIO()
    out_img.save(buf, format=fmt, quality=95 if fmt.upper() == "JPEG" else None)
    san_bytes = buf.getvalue()

    ssim_val = float(ssim_fn(orig_arr, san_arr, channel_axis=2, data_range=255))
    err = float(np.mean((orig_arr.astype(float) - san_arr.astype(float)) ** 2))
    psnr_val = 100.0 if err == 0 else float(psnr_fn(orig_arr, san_arr, data_range=255))
    latency = (time.perf_counter() - t0) * 1000.0

    return CDRResult(sanitized_bytes=san_bytes, ssim=ssim_val, psnr=psnr_val, latency_ms=latency)
