"""Shared steganography, payload verification, seeding, and MIME helpers."""

import random
import tempfile
from pathlib import Path

import jpegio as jio
import numpy as np
import torch
from PIL import Image

MAGIC_PAYLOAD = b"STEGOGUARD_TEST_PAYLOAD_V1_2026"


def seed_everything(seed: int = 42) -> None:
    """Seeds Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_payload(n_bytes: int) -> bytes:
    """Repeats MAGIC_PAYLOAD to produce an exact n_bytes test payload."""
    if n_bytes <= 0:
        return b""
    reps = n_bytes // len(MAGIC_PAYLOAD) + 1
    return (MAGIC_PAYLOAD * reps)[:n_bytes]


def _copy_icc(src: Image.Image, dst: Image.Image) -> Image.Image:
    icc = src.info.get("icc_profile")
    if icc:
        dst.info["icc_profile"] = icc
    return dst


def encode_lsb(img: Image.Image, payload: bytes, bit_plane: int = 0) -> Image.Image:
    """Embeds bytes into the chosen LSB bit-plane while preserving ICC metadata."""
    arr = np.array(img.convert("RGB"), dtype=np.uint8)
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    flat = arr.flatten()
    n = min(len(bits), len(flat))
    mask = np.uint8(0xFF ^ (1 << bit_plane))
    flat[:n] = (flat[:n] & mask) | (bits[:n] << bit_plane)
    return _copy_icc(img, Image.fromarray(flat.reshape(arr.shape)))


def encode_lsb_matching(img: Image.Image, payload: bytes, rng: np.random.Generator, bit_plane: int = 0) -> Image.Image:
    """Embeds bytes via ±1 LSB matching on the target bit-plane, preserving ICC metadata."""
    arr = np.array(img.convert("RGB"), dtype=np.uint8)
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    flat = arr.flatten()
    n = min(len(bits), len(flat))
    step = np.int16(1 << bit_plane)
    vals = flat[:n].astype(np.int16)
    mismatch = ((vals >> bit_plane) & 1) != bits[:n]
    signs = rng.choice(np.array([-1, 1], dtype=np.int16), size=n) * step
    signs = np.where(vals - step < 0, step, signs)
    signs = np.where(vals + step > 255, -step, signs)
    vals = np.where(mismatch, vals + signs, vals)
    flat[:n] = vals.astype(np.uint8)
    return _copy_icc(img, Image.fromarray(flat.reshape(arr.shape)))


def decode_lsb(img: Image.Image, n_bytes: int, bit_plane: int = 0) -> bytes:
    """Extracts n_bytes from the specified bit-plane of an RGB image."""
    arr = np.array(img.convert("RGB"), dtype=np.uint8)
    flat = arr.flatten()[: n_bytes * 8]
    return np.packbits(((flat >> bit_plane) & 1).astype(np.uint8)).tobytes()


def bit_error_rate(expected: bytes, actual: bytes) -> float:
    """Computes fraction of mismatched bits between expected and extracted payloads."""
    e_bits = np.unpackbits(np.frombuffer(expected, dtype=np.uint8))
    a_bits = np.unpackbits(np.frombuffer(actual, dtype=np.uint8))
    n = min(len(e_bits), len(a_bits))
    if n == 0:
        return 1.0
    return float(np.mean(e_bits[:n] != a_bits[:n]))


def detect_image_mime(raw: bytes) -> str:
    """Returns canonical image MIME type from magic bytes."""
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    return "application/octet-stream"


def _dct_ac_positions(coef: np.ndarray) -> np.ndarray:
    """Returns non-DC positions with |coef| >= 2 for JSteg-safe quantized-DCT embedding."""
    h, w = coef.shape
    dc_mask = (np.arange(h)[:, None] % 8 == 0) & (np.arange(w)[None, :] % 8 == 0)
    return np.argwhere((~dc_mask) & (np.abs(coef) >= 2))


def encode_jpeg_dct(src_jpg: Path, dst_jpg: Path, payload: bytes) -> int:
    """Embeds bytes into JPEG luminance quantized AC coefficients (|c| >= 2); returns bit count."""
    jpg = jio.read(str(src_jpg))
    coef = jpg.coef_arrays[0]
    pos = _dct_ac_positions(coef)
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    n = min(len(bits), len(pos))
    rows, cols = pos[:n, 0], pos[:n, 1]
    vals = coef[rows, cols].astype(np.int32)
    mags = (np.abs(vals) & ~1) | bits[:n].astype(np.int32)
    coef[rows, cols] = np.where(vals > 0, mags, -mags).astype(coef.dtype)
    jio.write(jpg, str(dst_jpg))
    return n


def decode_jpeg_dct(target: Path | bytes, n_bytes: int) -> bytes:
    """Extracts n_bytes from JPEG luminance quantized AC coefficients (|c| >= 2)."""
    if isinstance(target, bytes):
        with tempfile.NamedTemporaryFile(suffix=".jpg") as tmp:
            tmp.write(target)
            tmp.flush()
            jpg = jio.read(tmp.name)
            coef = jpg.coef_arrays[0].copy()
    else:
        jpg = jio.read(str(target))
        coef = jpg.coef_arrays[0].copy()
    pos = _dct_ac_positions(coef)
    n_bits = min(n_bytes * 8, len(pos))
    rows, cols = pos[:n_bits, 0], pos[:n_bits, 1]
    bits = (np.abs(coef[rows, cols].astype(np.int32)) & 1).astype(np.uint8)
    if n_bits < n_bytes * 8:
        bits = np.pad(bits, (0, n_bytes * 8 - n_bits))
    return np.packbits(bits).tobytes()
