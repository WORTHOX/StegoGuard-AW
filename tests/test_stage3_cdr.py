"""Regression tests for Stage 3 Active-Warden CDR hardening and fidelity."""

import io
from pathlib import Path

from PIL import Image

from stegoguard.config import DEFAULT_CONFIG
from stegoguard.stage1_structural import inspect_structural
from stegoguard.stage3_cdr import CDRResult, sanitize_image
from stegoguard.stego_utils import (
    MAGIC_PAYLOAD,
    bit_error_rate,
    decode_jpeg_dct,
    decode_lsb,
    encode_jpeg_dct,
    encode_lsb,
)


def _sample_rgb() -> Image.Image:
    real_dir = Path("data/real/cover")
    p = next(real_dir.glob("*.png")) if real_dir.is_dir() else next(Path("data/smoke/cover").glob("*.png"))
    with Image.open(p) as im:
        return im.convert("RGB")


def test_cdr_lossless_strip_and_pixel_cap_restored() -> None:
    prev_cap = Image.MAX_IMAGE_PIXELS
    img = _sample_rgb()
    res = sanitize_image(img, mode="lossless_strip", fmt="PNG")
    assert isinstance(res, CDRResult)
    assert res.ssim == 1.0
    assert res.psnr >= 99.0
    assert Image.MAX_IMAGE_PIXELS == prev_cap


def test_cdr_csprng_non_deterministic_and_destroys_bp0_and_bp1() -> None:
    img = _sample_rgb()
    buf0, buf1 = io.BytesIO(), io.BytesIO()
    encode_lsb(img, MAGIC_PAYLOAD, bit_plane=0).save(buf0, format="PNG")
    encode_lsb(img, MAGIC_PAYLOAD, bit_plane=1).save(buf1, format="PNG")

    r0a = sanitize_image(buf0.getvalue(), mode="active_warden", fmt="PNG")
    r0b = sanitize_image(buf0.getvalue(), mode="active_warden", fmt="PNG")
    assert r0a.sanitized_bytes != r0b.sanitized_bytes, "CDR used deterministic noise!"

    with Image.open(io.BytesIO(r0a.sanitized_bytes)) as s0:
        ber0 = bit_error_rate(MAGIC_PAYLOAD, decode_lsb(s0, len(MAGIC_PAYLOAD), bit_plane=0))
    assert 0.30 <= ber0 <= 0.70, f"bp0 BER={ber0:.2f} did not destroy payload"

    r1 = sanitize_image(buf1.getvalue(), mode="active_warden", fmt="PNG")
    with Image.open(io.BytesIO(r1.sanitized_bytes)) as s1:
        ber1 = bit_error_rate(MAGIC_PAYLOAD, decode_lsb(s1, len(MAGIC_PAYLOAD), bit_plane=1))
    assert 0.30 <= ber1 <= 0.70, f"bp1 BER={ber1:.2f} survived CDR!"
    assert r1.ssim >= DEFAULT_CONFIG.min_ssim - 0.01
    assert r1.psnr >= DEFAULT_CONFIG.min_psnr_db


def test_cdr_destroys_structural_and_jpeg_dct(tmp_path: Path) -> None:
    eof_p = next(Path("data/smoke/stego_structural").glob("*.jpg"))
    assert inspect_structural(eof_p).flagged is True
    res_eof = sanitize_image(eof_p, mode="active_warden", fmt="JPEG")
    assert inspect_structural(res_eof.sanitized_bytes).flagged is False

    src_jpg, st_jpg = tmp_path / "cov.jpg", tmp_path / "dct.jpg"
    _sample_rgb().save(src_jpg, format="JPEG", quality=80)
    encode_jpeg_dct(src_jpg, st_jpg, MAGIC_PAYLOAD)
    assert decode_jpeg_dct(st_jpg, len(MAGIC_PAYLOAD)) == MAGIC_PAYLOAD

    res_dct = sanitize_image(st_jpg, mode="active_warden", fmt="JPEG")
    ber_dct = bit_error_rate(MAGIC_PAYLOAD, decode_jpeg_dct(res_dct.sanitized_bytes, len(MAGIC_PAYLOAD)))
    assert ber_dct > 0.25, f"DCT payload survived CDR (BER={ber_dct:.2f})"
    assert res_dct.psnr >= DEFAULT_CONFIG.min_psnr_db
