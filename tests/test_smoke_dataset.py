"""Tests for smoke dataset generator and LSB encode/decode."""

from pathlib import Path

from scripts.make_smoke_dataset import (
    MAGIC_PAYLOAD,
    build_dataset,
    decode_lsb,
    encode_lsb,
    make_synthetic_image,
)


def test_lsb_roundtrip() -> None:
    img = make_synthetic_image(0)
    stego = encode_lsb(img, MAGIC_PAYLOAD)
    recovered = decode_lsb(stego, len(MAGIC_PAYLOAD))
    assert recovered == MAGIC_PAYLOAD


def test_build_dataset_smoke(tmp_path: Path) -> None:
    build_dataset(tmp_path, n_images=10)
    for cat in ("cover", "stego_structural", "stego_lsb", "stego_jpeg_shift"):
        assert (tmp_path / cat).is_dir()
        assert len(list((tmp_path / cat).iterdir())) > 0
    manifest = tmp_path / "manifest.csv"
    assert manifest.exists()
    assert manifest.stat().st_size > 0
    test_manifest = tmp_path / "test_manifest.csv"
    assert test_manifest.exists()
    assert test_manifest.stat().st_size > 0
