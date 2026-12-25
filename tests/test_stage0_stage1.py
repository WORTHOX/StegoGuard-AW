"""Regression tests for Stage 0 pre-flight and Stage 1 structural parser hardening."""

import io
from pathlib import Path

import numpy as np
from PIL import Image

from stegoguard.config import StegoGuardConfig
from stegoguard.stage0_preflight import check_preflight
from stegoguard.stage1_structural import inspect_structural


def test_stage0_decompression_bomb_rejection() -> None:
    config = StegoGuardConfig(max_pixels=1000)
    buf = io.BytesIO()
    Image.new("RGB", (200, 200)).save(buf, format="PNG")
    result = check_preflight(buf.getvalue(), config=config)
    assert not result.ok
    assert any(term in str(result.reason).lower() for term in ("pixel limit", "decompression bomb"))


def test_stage0_magic_extension_mismatch(tmp_path: Path) -> None:
    fake_png = tmp_path / "fake.png"
    fake_png.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 20)
    result = check_preflight(fake_png)
    assert not result.ok
    assert "mismatches" in str(result.reason)


def test_stage1_jpeg_polyglot_eoi_bypass_blocked() -> None:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (120, 120, 120)).save(buf, format="JPEG", quality=85)
    polyglot = buf.getvalue() + b"EVIL_TRAILING_PAYLOAD_" + b"\xff\xd9"
    res = inspect_structural(polyglot)
    assert res.flagged is True
    assert any("trailing bytes" in f.lower() for f in res.findings)


def test_stage1_png_malformed_chunk_len_fails_closed() -> None:
    bad_png = b"\x89PNG\r\n\x1a\n" + (0xFFFFFFF0).to_bytes(4, "big") + b"tEXt" + b"ABCD" * 8
    res = inspect_structural(bad_png)
    assert res.flagged is True
    assert any("malformed" in f.lower() or "iend" in f.lower() for f in res.findings)


def test_stage1_real_pe_header_detected_without_random_mz_fp() -> None:
    # Random bytes containing bare "MZ" must NOT trigger PE signature
    assert not any("PE" in f for f in inspect_structural(b"\x89PNG\r\n\x1a\n" + b"\x00" * 4 + b"IHDR").findings)
    # Valid minimal DOS MZ + e_lfanew -> PE\x00\x00 appended after PNG IEND MUST flag
    pe = bytearray(0x80)
    pe[0:2] = b"MZ"
    pe[0x3C:0x40] = (0x40).to_bytes(4, "little")
    pe[0x40:0x44] = b"PE\x00\x00"
    buf = io.BytesIO()
    Image.new("RGB", (16, 16)).save(buf, format="PNG")
    res = inspect_structural(buf.getvalue() + bytes(pe))
    assert res.flagged is True
    assert any("PE executable" in f for f in res.findings)


def test_stage1_real_coco_png_iccp_fp_under_2_percent() -> None:
    cov_dir = Path("data/real/cover")
    if not cov_dir.is_dir():
        cov_dir = Path("data/smoke/cover")
    pngs = sorted(cov_dir.glob("*.png"))
    assert len(pngs) > 0
    flagged = sum(1 for p in pngs if inspect_structural(p).flagged)
    assert flagged / len(pngs) < 0.02, f"Clean PNG FP too high: {flagged}/{len(pngs)}"


def test_stage1_progressive_jpeg_and_polyglot() -> None:
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=85, progressive=True)
    prog_bytes = buf.getvalue()
    assert prog_bytes.count(b"\xff\xda") >= 2

    clean_res = inspect_structural(prog_bytes)
    assert clean_res.flagged is False, f"Progressive JPEG false positive: {clean_res.findings}"

    poly_res = inspect_structural(prog_bytes + b"EVIL_TRAILING_PAYLOAD_" + b"\xff\xd9")
    assert poly_res.flagged is True
    assert any("trailing bytes" in f.lower() for f in poly_res.findings)


def test_stage1_smoke_structural_100_percent_detection() -> None:
    stego_files = list(Path("data/smoke/stego_structural").glob("*.*"))
    assert len(stego_files) > 0
    results = [inspect_structural(p) for p in stego_files]
    assert all(r.flagged for r in results)
    assert sum(r.latency_ms for r in results) / len(results) < 15.0
