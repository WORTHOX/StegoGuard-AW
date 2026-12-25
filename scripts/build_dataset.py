"""Builds uncompressed DIV2K tiled benchmark with source-level splits and real DCT stego."""

import argparse
import csv
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

import jpegio as jio
import numpy as np
from PIL import Image, PngImagePlugin

from stegoguard.config import DEFAULT_CONFIG
from stegoguard.stego_utils import (
    MAGIC_PAYLOAD,
    decode_jpeg_dct,
    decode_lsb,
    encode_jpeg_dct,
    encode_lsb,
    encode_lsb_matching,
    make_payload,
)

DIV2K_VALID_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
HEADERS = [
    "path",
    "cover_id",
    "source_id",
    "split",
    "label",
    "attack_type",
    "format",
    "bpp",
    "qf",
    "payload_bytes",
    "bit_plane",
]


def _download_div2k(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    tmp_zip = Path("/tmp/DIV2K_valid_HR.zip")
    print(f"Downloading {DIV2K_VALID_URL} ...")
    urllib.request.urlretrieve(DIV2K_VALID_URL, tmp_zip)
    with zipfile.ZipFile(tmp_zip) as zf:
        for i, name in enumerate(sorted(n for n in zf.namelist() if n.lower().endswith(".png"))):
            with zf.open(name) as f, Image.open(f) as im:
                im.convert("RGB").save(raw_dir / f"div2k_{i:03d}.png")
    tmp_zip.unlink(missing_ok=True)


def _extract_tiles(img_path: Path, tile_size: int, max_tiles: int, rng: np.random.Generator) -> list[Image.Image]:
    with Image.open(img_path) as im:
        arr = np.array(im.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    coords = [(r, c) for r in range(0, h - tile_size + 1, tile_size) for c in range(0, w - tile_size + 1, tile_size)]
    rng.shuffle(coords)
    tiles: list[Image.Image] = []
    for r, c in coords:
        crop = arr[r : r + tile_size, c : c + tile_size]
        if float(crop.std()) < 10.0:
            continue
        tiles.append(Image.fromarray(crop))
        if len(tiles) >= max_tiles:
            break
    return tiles


def _save_png(img: Image.Image, path: Path, icc: bytes | None = None, pnginfo=None) -> None:
    kwargs: dict = {}
    if icc:
        kwargs["icc_profile"] = icc
    if pnginfo is not None:
        kwargs["pnginfo"] = pnginfo
    img.save(path, format="PNG", **kwargs)


def _write_structural(
    dirs: dict[str, Path],
    tile: Image.Image,
    jpg_cov: Path,
    cid: int,
    sid: str,
    qf: int,
    rng: np.random.Generator,
    rows: list,
) -> None:
    chunk_bytes = DEFAULT_CONFIG.min_chunk_bytes_for_entropy + 512
    if cid % 4 == 0:
        out = dirs["stego_structural"] / f"eof_{cid:04d}.jpg"
        out.write_bytes(jpg_cov.read_bytes() + rng.bytes(512))
        rows.append([str(out), cid, sid, "test", 1, "structural_eof", "JPEG", 0.0, qf, 512, -1])
    elif cid % 4 == 1:
        # Polyglot EOF: appended payload ends with 0xFFD9 to test marker-walker fix
        out = dirs["stego_structural"] / f"eof_polyglot_{cid:04d}.jpg"
        out.write_bytes(jpg_cov.read_bytes() + rng.bytes(256) + b"\xff\xd9")
        rows.append([str(out), cid, sid, "test", 1, "structural_eof_polyglot", "JPEG", 0.0, qf, 258, -1])
    elif cid % 4 == 2:
        out = dirs["stego_structural"] / f"chunk_{cid:04d}.png"
        info = PngImagePlugin.PngInfo()
        info.add_text("Comment", rng.bytes(chunk_bytes).hex())
        _save_png(tile, out, pnginfo=info)
        rows.append([str(out), cid, sid, "test", 1, "structural_chunk", "PNG", 0.0, 0, chunk_bytes, -1])
    else:
        # Malformed PNG chunk length (fails open in naive parsers)
        out = dirs["stego_structural"] / f"chunk_malformed_{cid:04d}.png"
        raw_bytes = bytearray(b"\x89PNG\r\n\x1a\n")
        raw_bytes.extend((0xFFFFFFF0).to_bytes(4, "big") + b"tEXt" + rng.bytes(64))
        out.write_bytes(bytes(raw_bytes))
        rows.append([str(out), cid, sid, "test", 1, "structural_chunk_malformed", "PNG", 0.0, 0, 64, -1])


def _dct_capacity_bytes(jpg_path: Path) -> int:
    jpg = jio.read(str(jpg_path))
    coef = jpg.coef_arrays[0].copy()
    h, w = coef.shape
    dc_mask = (np.arange(h)[:, None] % 8 == 0) & (np.arange(w)[None, :] % 8 == 0)
    return int(np.sum((~dc_mask) & (np.abs(coef) >= 2))) // 8


def build_uncompressed_dataset(
    raw_dir: Path, out_dir: Path, tiles_per_image: int = 20, seed: int = 42, download: bool = False
) -> dict:
    """Builds leak-free source-split dataset with verified LSB/LSB±1/bitplane1/JPEG-DCT stego."""
    if not list(raw_dir.glob("*.png")):
        if download:
            _download_div2k(raw_dir)
        else:
            raise FileNotFoundError(f"No PNGs in {raw_dir}. Pass --download to fetch DIV2K valid HR.")

    dirs = {
        k: out_dir / k
        for k in (
            "cover_png",
            "cover_jpg",
            "stego_lsb_rep",
            "stego_lsb_match",
            "stego_bp1",
            "stego_jpeg_dct",
            "stego_structural",
            "vector_d_pooled",
        )
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    sources = sorted(raw_dir.glob("*.png"))
    perm = rng.permutation(len(sources))
    n_tr, n_va = int(len(sources) * 0.70), int(len(sources) * 0.15)
    split_map = {
        int(idx): ("train" if pos < n_tr else ("val" if pos < n_tr + n_va else "test")) for pos, idx in enumerate(perm)
    }

    rows: list[list] = []
    vec_d_rows: list[list] = []
    cid = 0
    lsb_ok = lsb_tot = dct_ok = dct_tot = 0
    max_cap_bytes = 256 * 256 * 3 // 8
    struct_count = 0

    for src_idx, src_path in enumerate(sources):
        split = split_map[src_idx]
        sid = src_path.stem
        tiles = _extract_tiles(src_path, DEFAULT_CONFIG.img_size, tiles_per_image, rng)
        for tile in tiles:
            # 1. Clean lossless PNG cover
            png_cov = dirs["cover_png"] / f"c_{cid:04d}.png"
            _save_png(tile, png_cov)
            rows.append([str(png_cov), cid, sid, split, 0, "none", "PNG", 0.0, 0, 0, -1])

            # 2. Spatial LSB replacement & ±1 LSB matching (bpp sweep on test; 0.2/0.4 on train/val)
            bpp = [0.05, 0.1, 0.2, 0.4][cid % 4] if split == "test" else (0.2 if cid % 2 == 0 else 0.4)
            n_bytes = max(len(MAGIC_PAYLOAD), int(max_cap_bytes * bpp))
            payload = make_payload(n_bytes)

            rep_img = encode_lsb(tile, payload, bit_plane=0)
            rep_p = dirs["stego_lsb_rep"] / f"rep_{bpp}_{cid:04d}.png"
            _save_png(rep_img, rep_p)
            rows.append([str(rep_p), cid, sid, split, 1, "lsb_rep", "PNG", bpp, 0, n_bytes, 0])

            m_img = encode_lsb_matching(tile, payload, rng, bit_plane=0)
            m_p = dirs["stego_lsb_match"] / f"match_{bpp}_{cid:04d}.png"
            _save_png(m_img, m_p)
            rows.append([str(m_p), cid, sid, split, 1, "lsb_match", "PNG", bpp, 0, n_bytes, 0])

            lsb_tot += 2
            with Image.open(rep_p) as im1, Image.open(m_p) as im2:
                lsb_ok += int(decode_lsb(im1, len(MAGIC_PAYLOAD), 0) == MAGIC_PAYLOAD)
                lsb_ok += int(decode_lsb(im2, len(MAGIC_PAYLOAD), 0) == MAGIC_PAYLOAD)

            # Bit-plane 1 test subset
            if split == "test" and cid % 2 == 0:
                bp1_img = encode_lsb(tile, payload, bit_plane=1)
                bp1_p = dirs["stego_bp1"] / f"bp1_{cid:04d}.png"
                _save_png(bp1_img, bp1_p)
                rows.append([str(bp1_p), cid, sid, split, 1, "lsb_bp1", "PNG", bpp, 0, n_bytes, 1])

            # 3. Matched JPEG cover + real quantized-DCT coefficient LSB stego
            qf = 80 if split == "test" else (75 if cid % 2 == 0 else 95)
            jpg_cov = dirs["cover_jpg"] / f"c_{cid:04d}_qf{qf}.jpg"
            tile.save(jpg_cov, format="JPEG", quality=qf)
            cap = _dct_capacity_bytes(jpg_cov)
            if cap >= len(MAGIC_PAYLOAD):
                rows.append([str(jpg_cov), cid, sid, split, 0, "none", "JPEG", 0.0, qf, 0, -1])
                dct_n = max(len(MAGIC_PAYLOAD), int(cap * (0.4 if cid % 2 == 0 else 0.7)))
                dct_n = min(cap, dct_n)
                dct_payload = make_payload(dct_n)
                dct_p = dirs["stego_jpeg_dct"] / f"dct_qf{qf}_{cid:04d}.jpg"
                encode_jpeg_dct(jpg_cov, dct_p, dct_payload)
                rows.append([str(dct_p), cid, sid, split, 1, "jpeg_dct", "JPEG", round(dct_n / cap, 2), qf, dct_n, -1])
                dct_tot += 1
                dct_ok += int(decode_jpeg_dct(dct_p, len(MAGIC_PAYLOAD)) == MAGIC_PAYLOAD)

            # 4. Stage 1 structural attacks (test split only — never in Stage 2 training)
            if split == "test" and struct_count < 160:
                _write_structural(dirs, tile, jpg_cov, cid, sid, qf, rng, rows)
                struct_count += 1

            # 5. Vector D: 40-image 0.03 bpp pooled covert campaign (test split only)
            if split == "test" and len(vec_d_rows) < 40:
                vd_bytes = max(len(MAGIC_PAYLOAD), int(max_cap_bytes * 0.03))
                vd_img = encode_lsb_matching(tile, make_payload(vd_bytes), rng, bit_plane=0)
                vd_p = dirs["vector_d_pooled"] / f"vd_{len(vec_d_rows):02d}.png"
                _save_png(vd_img, vd_p)
                vec_d_rows.append([str(vd_p), cid, sid, "test", 1, "vector_d_pooled", "PNG", 0.03, 0, vd_bytes, 0])

            cid += 1

    # Strict zero-leakage source_id check
    by_split: dict[str, set[str]] = {}
    for r in rows:
        by_split.setdefault(r[3], set()).add(r[2])
    sp_keys = list(by_split)
    for i in range(len(sp_keys)):
        for j in range(i + 1, len(sp_keys)):
            assert not (by_split[sp_keys[i]] & by_split[sp_keys[j]]), "Source image leakage detected!"

    assert lsb_tot > 0 and (lsb_ok / lsb_tot) >= 0.99, f"LSB survival too low: {lsb_ok}/{lsb_tot}"
    assert dct_tot > 0 and (dct_ok / dct_tot) >= 0.99, f"DCT survival too low: {dct_ok}/{dct_tot}"

    for name, flt in [
        ("manifest.csv", lambda _: True),
        ("train_manifest.csv", lambda s: s == "train"),
        ("val_manifest.csv", lambda s: s == "val"),
        ("test_manifest.csv", lambda s: s == "test"),
    ]:
        with open(out_dir / name, "w", newline="") as f:
            csv.writer(f).writerows([HEADERS] + [r for r in rows if flt(r[3])])
    with open(out_dir / "vector_d_manifest.csv", "w", newline="") as f:
        csv.writer(f).writerows([HEADERS] + vec_d_rows)

    meta = {
        "source": str(raw_dir),
        "seed": seed,
        "total_tiles": cid,
        "source_counts": {k: len(v) for k, v in by_split.items()},
        "manifest_rows": len(rows),
        "vector_d_rows": len(vec_d_rows),
        "pre_cdr_lsb_verified": f"{lsb_ok}/{lsb_tot} ({lsb_ok / lsb_tot * 100:.2f}%)",
        "pre_cdr_dct_verified": f"{dct_ok}/{dct_tot} ({dct_ok / dct_tot * 100:.2f}%)",
        "manifest_sha256": hashlib.sha256((out_dir / "manifest.csv").read_bytes()).hexdigest(),
        "test_manifest_sha256": hashlib.sha256((out_dir / "test_manifest.csv").read_bytes()).hexdigest(),
    }
    (out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", type=Path, default=Path("data/raw_div2k"))
    p.add_argument("--out", type=Path, default=Path("data/div2k"))
    p.add_argument("--tiles-per-image", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--download", action="store_true")
    args = p.parse_args()
    build_uncompressed_dataset(args.raw_dir, args.out, args.tiles_per_image, args.seed, args.download)
