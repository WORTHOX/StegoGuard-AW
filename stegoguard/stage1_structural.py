"""Stage 1: Deterministic Structural & Container Steganalysis Gate."""

import base64
import binascii
import math
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from stegoguard.config import DEFAULT_CONFIG, StegoGuardConfig

DANGEROUS_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"PK\x03\x04", "ZIP archive"),
    (b"\x7fELF", "ELF binary"),
    (b"MZ", "Windows PE executable"),
    (b"<?php", "PHP script"),
    (b"<script", "HTML/JS script"),
    (b"powershell", "PowerShell script"),
    (b"#!/", "Unix shebang"),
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
    counts = Counter(data)
    n = len(data)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _find_signatures(data: bytes) -> list[str]:
    """Finds dangerous script or binary signatures in byte stream."""
    return [name for sig, name in DANGEROUS_SIGNATURES if sig in data]


def _scan_jpeg(data: bytes, config: StegoGuardConfig) -> list[str]:
    """Scans JPEG for trailing EOF bytes and high-entropy / malicious APP chunks."""
    findings: list[str] = []
    eoi = data.rfind(b"\xff\xd9")
    if eoi != -1 and eoi + 2 < len(data):
        trailing = data[eoi + 2 :]
        findings.append(f"JPEG trailing bytes: {len(trailing)}")
        findings.extend(f"Trailing signature: {s}" for s in _find_signatures(trailing))

    idx, n = 2, len(data)
    while idx < n - 4 and data[idx] == 0xFF:
        m = data[idx + 1]
        if m in (0xD8, 0xD9, 0x00) or (0xD0 <= m <= 0xD7):
            idx += 2
            continue
        seg_len = int.from_bytes(data[idx + 2 : idx + 4], "big")
        payload = data[idx + 4 : idx + 2 + seg_len]
        if m == 0xDA:
            break
        if 0xE1 <= m <= 0xEF or m == 0xFE:
            name = f"APP{m - 0xE0}" if m != 0xFE else "COM"
            findings.extend(f"{name} signature: {s}" for s in _find_signatures(payload))
            if len(payload) > 256 and shannon_entropy(payload) > config.entropy_threshold:
                findings.append(f"{name} high entropy: {len(payload)} bytes")
        idx += 2 + seg_len
    return findings


def _scan_png(data: bytes, config: StegoGuardConfig) -> list[str]:
    """Scans PNG chunks for trailing EOF bytes and high-entropy ancillary chunks."""
    findings: list[str] = []
    idx, n = 8, len(data)
    while idx + 8 <= n:
        chunk_len = int.from_bytes(data[idx : idx + 4], "big")
        tag = data[idx + 4 : idx + 8]
        idx += 8
        payload = data[idx : idx + chunk_len]
        idx += chunk_len + 4
        tag_str = tag.decode("latin1", errors="replace")
        if tag == b"IEND":
            if idx < n:
                findings.append(f"PNG trailing bytes: {n - idx}")
                findings.extend(f"Trailing signature: {s}" for s in _find_signatures(data[idx:]))
            break
        if tag in (b"tEXt", b"zTXt", b"iTXt") or tag_str[0].islower():
            findings.extend(f"{tag_str} signature: {s}" for s in _find_signatures(payload))
            ent = shannon_entropy(payload)
            text_val = payload.split(b"\x00", 1)[-1]
            try:
                ent = max(ent, shannon_entropy(bytes.fromhex(text_val.decode("ascii"))))
            except (ValueError, binascii.Error, UnicodeDecodeError):
                pass
            try:
                ent = max(ent, shannon_entropy(base64.b64decode(text_val, validate=True)))
            except (ValueError, binascii.Error, UnicodeDecodeError):
                pass
            if len(payload) > 256 and ent > config.entropy_threshold:
                findings.append(f"{tag_str} high entropy: {ent:.2f} bits/byte")
    return findings


def inspect_structural(
    target: Path | str | bytes,
    config: StegoGuardConfig = DEFAULT_CONFIG,
) -> StructuralResult:
    """Runs deterministic structural checks on raw image bytes."""
    t0 = time.perf_counter()
    data = Path(target).read_bytes() if isinstance(target, (str, Path)) else target
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        findings = _scan_png(data, config)
    elif data.startswith(b"\xff\xd8\xff"):
        findings = _scan_jpeg(data, config)
    else:
        findings = ["Unknown or unsupported file format"]
    latency = (time.perf_counter() - t0) * 1000.0
    return StructuralResult(flagged=len(findings) > 0, findings=tuple(findings), latency_ms=latency)
