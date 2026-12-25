"""Generates lightweight synthetic smoke dataset for fast CI unit tests."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, PngImagePlugin

from stegoguard.config import DEFAULT_CONFIG
from stegoguard.stego_utils import MAGIC_PAYLOAD, decode_lsb, encode_jpeg_dct, encode_lsb, make_payload

__all__ = ["MAGIC_PAYLOAD", "build_dataset", "decode_lsb", "encode_lsb", "make_synthetic_image"]


def make_synthetic_image(idx: int, size: int = 256) -> Image.Image:
    """Creates textured synthetic RGB image."""
    rng = np.random.default_rng(42 + idx)
    x = np.linspace(0, 4 * np.pi, size)
    xx, yy = np.meshgrid(x, x)
    base = (np.sin(xx + idx) * np.cos(yy) * 50 + 128).astype(np.int16)
    noise = rng.integers(-40, 40, (size, size, 3), dtype=np.int16)
    return Image.fromarray(np.clip(base[:, :, None] + noise, 0, 255).astype(np.uint8))


def build_dataset(out_dir: Path, n_images: int = 40, seed: int = 42) -> None:
    """Builds 4-category smoke dataset with >=4KB PNG chunks and real JPEG DCT stego."""
    dirs = {k: out_dir / k for k in ("cover", "stego_structural", "stego_lsb", "stego_jpeg_shift")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n_tr, n_va = int(n_images * 0.70), int(n_images * 0.15)
    chunk_bytes = DEFAULT_CONFIG.min_chunk_bytes_for_entropy + 512
    rows: list[list] = []

    for i in range(n_images):
        split = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
        qf = 80 if split == "test" else (75 if i % 2 == 0 else 95)
        raw = make_synthetic_image(i)

        png_cov = dirs["cover"] / f"cover_{i:04d}.png"
        raw.save(png_cov)
        rows.append([str(png_cov), i, split, 0, "none", 0.0, 0])

        jpg_cov = dirs["cover"] / f"cover_{i:04d}_qf{qf}.jpg"
        raw.save(jpg_cov, format="JPEG", quality=qf)
        rows.append([str(jpg_cov), i, split, 0, "none", 0.0, qf])

        if i % 2 == 0:
            s_eof = dirs["stego_structural"] / f"stego_eof_{i:04d}.jpg"
            raw.save(s_eof, format="JPEG", quality=qf)
            with open(s_eof, "ab") as f:
                f.write(rng.bytes(512))
            rows.append([str(s_eof), i, split, 1, "structural_eof", 0.0, qf])
        else:
            s_chk = dirs["stego_structural"] / f"stego_chunk_{i:04d}.png"
            info = PngImagePlugin.PngInfo()
            info.add_text("Comment", rng.bytes(chunk_bytes).hex())
            raw.save(s_chk, pnginfo=info)
            rows.append([str(s_chk), i, split, 1, "structural_chunk", 0.0, 0])

        bpp = 0.2 if i % 2 == 0 else 0.4
        payload = make_payload(max(len(MAGIC_PAYLOAD), int((256 * 256 * 3 * bpp) / 8)))
        lsb_p = dirs["stego_lsb"] / f"stego_lsb_{bpp}_{i:04d}.png"
        encode_lsb(raw, payload, bit_plane=0).save(lsb_p)
        rows.append([str(lsb_p), i, split, 1, "lsb", bpp, 0])

        dct_p = dirs["stego_jpeg_shift"] / f"dct_qf{qf}_{i:04d}.jpg"
        encode_jpeg_dct(jpg_cov, dct_p, MAGIC_PAYLOAD)
        rows.append([str(dct_p), i, split, 1, "jpeg_dct", 0.05, qf])

    hdrs = ["path", "cover_id", "split", "label", "attack_type", "bpp", "qf"]
    for name, fn in [
        ("manifest.csv", lambda _: True),
        ("train_manifest.csv", lambda s: s == "train"),
        ("val_manifest.csv", lambda s: s == "val"),
        ("test_manifest.csv", lambda s: s == "test"),
    ]:
        with open(out_dir / name, "w", newline="") as f:
            csv.writer(f).writerows([hdrs] + [r for r in rows if fn(r[2])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/smoke"))
    parser.add_argument("--n", type=int, default=40)
    args = parser.parse_args()
    build_dataset(args.out, args.n)
    print(f"Smoke dataset generated at {args.out} ({args.n} synthetic covers)")
