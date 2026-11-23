"""Generates scientifically sound benchmark dataset with strict splits and matched JPEG QF."""

import argparse
import csv
import io
import os
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin

MAGIC_PAYLOAD = b"STEGOGUARD_TEST_PAYLOAD_V1_2026"


def encode_lsb(img: Image.Image, payload: bytes) -> Image.Image:
    """Embeds byte payload into LSB of image array."""
    arr = np.array(img, dtype=np.uint8)
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    flat = arr.flatten()
    n = min(len(bits), len(flat))
    flat[:n] = (flat[:n] & 0xFE) | bits[:n]
    return Image.fromarray(flat.reshape(arr.shape))


def decode_lsb(img: Image.Image, n_bytes: int) -> bytes:
    """Extracts byte payload from image LSB."""
    arr = np.array(img, dtype=np.uint8)
    flat = arr.flatten()[: n_bytes * 8]
    return np.packbits((flat & 1).astype(np.uint8)).tobytes()


def make_synthetic_image(idx: int, size: int = 256) -> Image.Image:
    """Creates textured synthetic RGB image."""
    rng = np.random.default_rng(42 + idx)
    x = np.linspace(0, 4 * np.pi, size)
    xx, yy = np.meshgrid(x, x)
    base = (np.sin(xx + idx) * np.cos(yy) * 50 + 128).astype(np.int16)
    noise = rng.integers(-40, 40, (size, size, 3), dtype=np.int16)
    rgb = np.clip(base[:, :, None] + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(rgb)


def _generate_cover_variants(
    dirs: dict[str, Path], raw: Image.Image, i: int, split: str, qf: int, rows: list
) -> Image.Image:
    png_p = dirs["cover"] / f"cover_{i:04d}.png"
    raw.save(png_p)
    rows.append([str(png_p), i, split, 0, "none", 0.0, 0])

    buf = io.BytesIO()
    raw.save(buf, format="JPEG", quality=qf)
    jpeg_img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    jpg_p = dirs["cover"] / f"cover_{i:04d}_qf{qf}.jpg"
    raw.save(jpg_p, quality=qf)
    rows.append([str(jpg_p), i, split, 0, "none", 0.0, qf])
    return jpeg_img


def _generate_stego_variants(
    dirs: dict[str, Path], raw: Image.Image, jpg_img: Image.Image, i: int, split: str, qf: int, rows: list
) -> None:
    if i % 2 == 0:
        s_eof = dirs["stego_structural"] / f"stego_eof_{i:04d}.jpg"
        raw.save(s_eof, quality=qf)
        with open(s_eof, "ab") as f:
            f.write(os.urandom(512))
        rows.append([str(s_eof), i, split, 1, "structural_eof", 0.0, qf])
    else:
        s_chk = dirs["stego_structural"] / f"stego_chunk_{i:04d}.png"
        info = PngImagePlugin.PngInfo()
        info.add_text("Comment", os.urandom(512).hex())
        raw.save(s_chk, pnginfo=info)
        rows.append([str(s_chk), i, split, 1, "structural_chunk", 0.0, 0])

    bpp = 0.2 if i % 2 == 0 else 0.4
    n_bytes = max(len(MAGIC_PAYLOAD), int((256 * 256 * 3 * bpp) / 8))
    payload = (MAGIC_PAYLOAD * (n_bytes // len(MAGIC_PAYLOAD) + 1))[:n_bytes]
    lsb_p = dirs["stego_lsb"] / f"stego_lsb_{bpp}_{i:04d}.png"
    encode_lsb(raw, payload).save(lsb_p)
    rows.append([str(lsb_p), i, split, 1, "lsb", bpp, 0])

    shift_p = dirs["stego_jpeg_shift"] / f"shift_qf{qf}_{i:04d}.jpg"
    encode_lsb(jpg_img, payload).save(shift_p, quality=qf)
    rows.append([str(shift_p), i, split, 1, "jpeg_shift", bpp, qf])


def build_dataset(out_dir: Path, n_images: int = 60, cover_dir: Path | None = None) -> None:
    """Builds benchmark dataset with 70/15/15 image-level split and matched QFs."""
    dirs = {k: out_dir / k for k in ("cover", "stego_structural", "stego_lsb", "stego_jpeg_shift")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    real = (
        sorted([p for p in cover_dir.glob("*.*") if p.suffix.lower() in (".png", ".jpg", ".jpeg")])
        if cover_dir and cover_dir.is_dir()
        else []
    )
    total = min(len(real), n_images) if real and n_images > 0 else (len(real) if real else n_images)
    n_tr, n_va = int(total * 0.70), int(total * 0.15)
    rows: list[list] = []

    for i in range(total):
        split = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
        qf = 80 if split == "test" else (75 if i % 2 == 0 else 95)
        raw_img = Image.open(real[i]).convert("RGB").resize((256, 256)) if real else make_synthetic_image(i)
        jpg_img = _generate_cover_variants(dirs, raw_img, i, split, qf, rows)
        _generate_stego_variants(dirs, raw_img, jpg_img, i, split, qf, rows)

    hdrs = ["path", "cover_id", "split", "label", "attack_type", "bpp", "qf"]
    for name, flt in [
        ("manifest.csv", lambda _: True),
        ("train_manifest.csv", lambda s: s == "train"),
        ("val_manifest.csv", lambda s: s == "val"),
        ("test_manifest.csv", lambda s: s == "test"),
    ]:
        with open(out_dir / name, "w", newline="") as f:
            csv.writer(f).writerows([hdrs] + [r for r in rows if flt(r[2])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/smoke"))
    parser.add_argument("--cover-dir", type=Path, default=None)
    parser.add_argument("--n", type=int, default=60)
    args = parser.parse_args()
    build_dataset(args.out, args.n, cover_dir=args.cover_dir)
    print(f"Dataset generated at {args.out} (covers: {args.n}, cover_dir: {args.cover_dir})")
