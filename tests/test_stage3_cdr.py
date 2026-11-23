"""Tests for Stage 3 Active-Warden CDR sanitization and fidelity guards."""

import io
from pathlib import Path

from PIL import Image

from scripts.make_smoke_dataset import MAGIC_PAYLOAD, decode_lsb
from stegoguard.stage1_structural import inspect_structural
from stegoguard.stage3_cdr import CDRResult, sanitize_image


def test_cdr_lossless_strip() -> None:
    cover_p = next(Path("data/smoke/cover").glob("*.png"))
    res = sanitize_image(cover_p, mode="lossless_strip", fmt="PNG")
    assert isinstance(res, CDRResult)
    assert res.ssim == 1.0
    assert res.psnr > 80.0


def test_cdr_lsb_payload_destruction() -> None:
    lsb_p = next(Path("data/smoke/stego_lsb").glob("*.png"))
    # Verify payload exists before CDR
    with Image.open(lsb_p) as img:
        assert decode_lsb(img, len(MAGIC_PAYLOAD)) == MAGIC_PAYLOAD

    # Sanitize with Active Warden
    res = sanitize_image(lsb_p, mode="active_warden", fmt="PNG")
    with Image.open(io.BytesIO(res.sanitized_bytes)) as san_img:
        recovered = decode_lsb(san_img, len(MAGIC_PAYLOAD))
        assert recovered != MAGIC_PAYLOAD, "Payload survived Active CDR!"

    assert res.ssim >= 0.95
    assert res.psnr >= 36.0


def test_cdr_structural_destruction() -> None:
    eof_p = next(Path("data/smoke/stego_structural").glob("*.jpg"))
    assert inspect_structural(eof_p).flagged is True

    res = sanitize_image(eof_p, mode="active_warden", fmt="JPEG")
    san_struct = inspect_structural(res.sanitized_bytes)
    assert san_struct.flagged is False, "Structural payload survived CDR container scrub!"
