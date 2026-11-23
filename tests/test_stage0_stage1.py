"""Tests for Stage 0 pre-flight and Stage 1 structural gates."""

import io
from pathlib import Path

from PIL import Image

from stegoguard.config import StegoGuardConfig
from stegoguard.stage0_preflight import check_preflight
from stegoguard.stage1_structural import inspect_structural


def test_stage0_decompression_bomb_rejection() -> None:
    # Construct a synthetic in-memory image declaring dimensions beyond budget
    config = StegoGuardConfig(max_pixels=1000)
    img = Image.new("RGB", (200, 200))  # 40,000 pixels > 1,000
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    result = check_preflight(buf.getvalue(), config=config)
    assert not result.ok
    assert any(term in str(result.reason).lower() for term in ("pixel limit", "exceeds limit", "decompression bomb"))


def test_stage0_magic_extension_mismatch(tmp_path: Path) -> None:
    fake_png = tmp_path / "fake.png"
    fake_png.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 20)  # JPEG magic with .png extension
    result = check_preflight(fake_png)
    assert not result.ok
    assert "mismatches" in str(result.reason)


def test_stage1_clean_covers_zero_false_positives() -> None:
    cover_dir = Path("data/smoke/cover")
    cover_files = list(cover_dir.glob("*.*"))
    assert len(cover_files) > 0

    flagged_count = 0
    for p in cover_files:
        res = inspect_structural(p)
        if res.flagged:
            flagged_count += 1
    fpr = flagged_count / len(cover_files)
    assert fpr == 0.0, f"False positives detected on clean covers: {flagged_count}/{len(cover_files)}"


def test_stage1_structural_stego_100_percent_detection() -> None:
    stego_dir = Path("data/smoke/stego_structural")
    stego_files = list(stego_dir.glob("*.*"))
    assert len(stego_files) > 0

    detected_count = 0
    latencies: list[float] = []
    for p in stego_files:
        res = inspect_structural(p)
        if res.flagged:
            detected_count += 1
        latencies.append(res.latency_ms)

    detection_rate = detected_count / len(stego_files)
    avg_latency = sum(latencies) / len(latencies)
    print(
        f"\n[Stage 1 Performance] Detected: {detected_count}/{len(stego_files)} ({detection_rate * 100:.1f}%), Avg Latency: {avg_latency:.3f} ms/image"
    )
    assert detection_rate == 1.0, f"Detection rate: {detection_rate * 100:.1f}% < 100%"
    assert avg_latency < 10.0, f"Average latency {avg_latency:.2f} ms exceeds 10 ms threshold"
