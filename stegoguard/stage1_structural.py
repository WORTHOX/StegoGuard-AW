"""Stage 1: Deterministic Structural & Container Steganalysis Gate."""

import base64
import binascii
import math
import time
import zlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from stegoguard.config import DEFAULT_CONFIG, StegoGuardConfig

MAX_ZLIB_BYTES = 2 * 1024 * 1024
DANGEROUS_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"PK\x03\x04", "ZIP archive"),
    (b"\x7fELF", "ELF binary"),
    (b"<?php", "PHP script"),
    (b"<script", "HTML/JS script"),
    (b"powershell", "PowerShell script"),
    (b"#!/", "Unix shebang"),
)
SKIP_PNG_CHUNKS = frozenset(
    {b"IHDR", b"PLTE", b"IDAT", b"tRNS", b"gAMA", b"cHRM", b"sRGB", b"pHYs", b"sBIT", b"bKGD", b"tIME"}
)


@dataclass(frozen=True, slots=True)
class StructuralResult:
    """Structural inspection verdict and findings."""

    flagged: bool
    findings: tuple[str, ...]
    latency_ms: float


def shannon_entropy(data: bytes) -> float:
    """Computes byte-level Shannon entropy in bits/byte."""
    if not data:
        return 0.0
    n = len(data)
    return -sum((c / n) * math.log2(c / n) for c in Counter(data).values())


def _has_valid_pe(data: bytes) -> bool:
    """Detects Windows PE executables via DOS e_lfanew -> PE\\x00\\x00 validation."""
    pos = data.find(b"MZ")
    while pos != -1:
        if pos + 0x40 <= len(data):
            pe_off = int.from_bytes(data[pos + 0x3C : pos + 0x40], "little")
            if 0x40 <= pe_off <= len(data) - pos - 4 and data[pos + pe_off : pos + pe_off + 4] == b"PE\x00\x00":
                return True
        pos = data.find(b"MZ", pos + 2)
    return False


def _find_signatures(data: bytes) -> list[str]:
    """Finds verified executable/archive/script signatures in raw bytes."""
    hits = [name for sig, name in DANGEROUS_SIGNATURES if sig in data]
    if _has_valid_pe(data):
        hits.append("Windows PE executable")
    return hits


def _scan_payload(name: str, payload: bytes, config: StegoGuardConfig, check_encoded: bool = False) -> list[str]:
    """Checks a metadata payload for dangerous signatures and high Shannon entropy."""
    hits = [f"{name} signature: {s}" for s in _find_signatures(payload)]
    ent = shannon_entropy(payload)
    if check_encoded:
        text_val = payload.split(b"\x00", 1)[-1]
        for decoder in (lambda b: bytes.fromhex(b.decode("ascii")), lambda b: base64.b64decode(b, validate=True)):
            try:
                decoded = decoder(text_val)
                ent = max(ent, shannon_entropy(decoded))
                hits.extend(f"{name} signature: {s}" for s in _find_signatures(decoded))
            except (ValueError, binascii.Error, UnicodeDecodeError):
                continue
    if len(payload) >= config.min_chunk_bytes_for_entropy and ent > config.entropy_threshold:
        hits.append(f"{name} high entropy: {ent:.2f} bits/byte ({len(payload)} bytes)")
    return hits


def _scan_jpeg_ecs(data: bytes, start: int) -> int:
    """Scans JPEG entropy-coded data skipping byte-stuffing and RST markers to true EOI."""
    pos, n = start, len(data)
    while pos < n:
        if data[pos] != 0xFF:
            pos += 1
            continue
        while pos < n and data[pos] == 0xFF:
            pos += 1
        if pos >= n:
            return -1
        m = data[pos]
        if m == 0xD9:
            return pos + 1
        if m == 0x00 or 0xD0 <= m <= 0xD7:
            pos += 1
            continue
        return -1
    return -1


def _scan_jpeg(data: bytes, config: StegoGuardConfig) -> list[str]:
    """Sequentially walks JPEG markers to find the real EOI and audit APP/COM segments."""
    findings: list[str] = []
    idx, n, eoi_end = 2, len(data), -1
    while idx < n:
        if data[idx] != 0xFF:
            return [*findings, "Malformed JPEG marker alignment"]
        while idx < n and data[idx] == 0xFF:
            idx += 1
        if idx >= n:
            break
        m = data[idx]
        idx += 1
        if m in (0x01,) or 0xD0 <= m <= 0xD7:
            continue
        if m == 0xD9:
            eoi_end = idx
            break
        if idx + 2 > n:
            return [*findings, "Truncated JPEG segment header"]
        seg_len = int.from_bytes(data[idx : idx + 2], "big")
        if seg_len < 2 or idx + seg_len > n:
            return [*findings, "Malformed JPEG segment length"]
        payload = data[idx + 2 : idx + seg_len]
        idx += seg_len
        if 0xE1 <= m <= 0xEF or m == 0xFE:
            name = f"APP{m - 0xE0}" if m != 0xFE else "COM"
            findings.extend(_scan_payload(name, payload, config))
        if m == 0xDA:
            eoi_end = _scan_jpeg_ecs(data, idx)
            break
    if eoi_end == -1:
        findings.append("Missing or malformed JPEG EOI marker")
    elif eoi_end < n:
        trailing = data[eoi_end:]
        findings.append(f"JPEG trailing bytes: {len(trailing)}")
        findings.extend(f"Trailing signature: {s}" for s in _find_signatures(trailing))
    return findings


def _safe_inflate(compressed: bytes) -> tuple[bytes | None, bool]:
    """Safely inflates zlib bytes with a hard output cap to block zip bombs."""
    try:
        dec = zlib.decompressobj()
        out = dec.decompress(compressed, MAX_ZLIB_BYTES)
        if dec.unconsumed_tail:
            return None, True
        return out, False
    except zlib.error:
        return None, True


def _scan_png(data: bytes, config: StegoGuardConfig) -> list[str]:
    """Strictly validates PNG chunk boundaries, inflates compressed metadata, and checks IEND."""
    findings: list[str] = []
    idx, n, seen_iend = 8, len(data), False
    while idx < n:
        if idx + 8 > n:
            findings.append("Truncated PNG chunk header")
            return findings
        chunk_len = int.from_bytes(data[idx : idx + 4], "big")
        tag = data[idx + 4 : idx + 8]
        if idx + 8 + chunk_len + 4 > n:
            findings.append("Malformed PNG chunk length")
            return findings
        payload = data[idx + 8 : idx + 8 + chunk_len]
        idx += 8 + chunk_len + 4
        if tag == b"IEND":
            seen_iend = True
            if idx < n:
                findings.append(f"PNG trailing bytes: {n - idx}")
                findings.extend(f"Trailing signature: {s}" for s in _find_signatures(data[idx:]))
            break
        if tag in SKIP_PNG_CHUNKS:
            continue
        tag_str = tag.decode("latin1", errors="replace")
        if tag in (b"iCCP", b"zTXt"):
            sep = payload.find(b"\x00")
            if sep == -1 or sep + 2 > len(payload):
                findings.append(f"Malformed {tag_str} chunk header")
                continue
            inflated, err = _safe_inflate(payload[sep + 2 :])
            if err or inflated is None:
                findings.append(f"Malformed {tag_str} zlib stream")
            elif tag == b"iCCP":
                findings.extend(f"iCCP signature: {s}" for s in _find_signatures(inflated))
            else:
                findings.extend(_scan_payload(tag_str, inflated, config))
        elif tag == b"iTXt":
            parts = payload.split(b"\x00", 2)
            if len(parts) == 3 and len(parts[2]) >= 2 and parts[2][0] == 1:
                inflated, err = _safe_inflate(parts[2][2:])
                findings.append("Malformed iTXt zlib stream") if (err or inflated is None) else findings.extend(
                    _scan_payload("iTXt", inflated, config)
                )
            else:
                findings.extend(_scan_payload("iTXt", payload, config, check_encoded=True))
        elif tag == b"tEXt" or tag_str[0].islower():
            findings.extend(_scan_payload(tag_str, payload, config, check_encoded=True))
    if not seen_iend:
        findings.append("Missing PNG IEND chunk")
    return findings


def inspect_structural(
    target: Path | str | bytes,
    config: StegoGuardConfig = DEFAULT_CONFIG,
) -> StructuralResult:
    """Runs deterministic fail-closed structural checks on raw image bytes."""
    t0 = time.perf_counter()
    data = Path(target).read_bytes() if isinstance(target, (str, Path)) else target
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        findings = _scan_png(data, config)
    elif data.startswith(b"\xff\xd8\xff"):
        findings = _scan_jpeg(data, config)
    else:
        findings = ["Unknown or unsupported file format"]
    return StructuralResult(
        flagged=len(findings) > 0, findings=tuple(findings), latency_ms=(time.perf_counter() - t0) * 1000.0
    )
