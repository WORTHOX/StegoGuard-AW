"""Stage 0: Sandboxed Pre-Flight Parser and Resource Guard."""

import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from stegoguard.config import DEFAULT_CONFIG, StegoGuardConfig


@dataclass(frozen=True, slots=True)
class PreFlightResult:
    """Pre-flight check evaluation result."""

    ok: bool
    format: str = ""
    width: int = 0
    height: int = 0
    reason: str | None = None


def _check_magic(header: bytes, ext: str) -> tuple[bool, str, str | None]:
    """Validates magic bytes against file format."""
    is_png = header.startswith(b"\x89PNG\r\n\x1a\n")
    is_jpg = header.startswith(b"\xff\xd8\xff")
    if not (is_png or is_jpg):
        return False, "", "Invalid image magic bytes"
    fmt = "PNG" if is_png else "JPEG"
    if ext and ext not in (".png", ".jpg", ".jpeg"):
        return False, fmt, f"Unsupported file extension: {ext}"
    if (ext == ".png" and fmt != "PNG") or (ext in (".jpg", ".jpeg") and fmt != "JPEG"):
        return False, fmt, f"Extension {ext} mismatches magic format {fmt}"
    return True, fmt, None


def check_preflight(
    target: Path | str | bytes,
    config: StegoGuardConfig = DEFAULT_CONFIG,
) -> PreFlightResult:
    """Validates magic bytes, size cap, and dimensions without decoding pixels."""
    if isinstance(target, (str, Path)):
        p = Path(target)
        if not p.is_file():
            return PreFlightResult(ok=False, reason=f"File not found: {p}")
        if p.stat().st_size > config.max_file_mb * 1024 * 1024:
            return PreFlightResult(ok=False, reason="File exceeds size limit")
        raw_header = p.read_bytes()[:16]
        ext = p.suffix.lower()
        stream = p
    else:
        if len(target) > config.max_file_mb * 1024 * 1024:
            return PreFlightResult(ok=False, reason="Payload exceeds size limit")
        raw_header = target[:16]
        ext = ""
        stream = io.BytesIO(target)

    valid_magic, fmt, reason = _check_magic(raw_header, ext)
    if not valid_magic:
        return PreFlightResult(ok=False, format=fmt, reason=reason)

    prev_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = config.max_pixels
    try:
        with Image.open(stream) as img:
            w, h = img.size
            if w * h > config.max_pixels:
                return PreFlightResult(ok=False, format=fmt, width=w, height=h, reason="Dimensions exceed pixel limit")
            return PreFlightResult(ok=True, format=fmt, width=w, height=h)
    except (ValueError, OSError, Image.DecompressionBombError) as e:
        return PreFlightResult(ok=False, format=fmt, reason=f"Header inspection failed: {e}")
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max
