"""StegoGuard-AW Forensic Optical Lab Workbench (Hardened FastAPI Gateway)."""

import base64
import binascii
import io
import json
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image, ImageOps
from torchvision import transforms

from stegoguard.config import DEFAULT_CONFIG
from stegoguard.models.srm_cnn import SRMFilterBank
from stegoguard.pipeline import StegoGuardPipeline
from stegoguard.stage0_preflight import check_preflight, safe_max_pixels
from stegoguard.stage1_structural import inspect_structural
from stegoguard.stego_utils import (
    MAGIC_PAYLOAD,
    bit_error_rate,
    decode_lsb,
    detect_image_mime,
    encode_lsb,
    encode_lsb_matching,
    make_payload,
)

PROJECT_ROOT = Path(__file__).resolve().parent
BENCHMARK_JSON = PROJECT_ROOT / "results" / "benchmark_report.json"
MAX_UPLOAD_BYTES = DEFAULT_CONFIG.max_file_mb * 1024 * 1024
MAX_VERIFY_B64_CHARS = (MAX_UPLOAD_BYTES * 4) // 3 + 1024
_RATE_LOCK = threading.Lock()
_RATE_LOG: dict[str, deque[float]] = defaultdict(deque)
_INDEX_HTML = (PROJECT_ROOT / "static" / "index.html").read_text(encoding="utf-8")
_SRM_BANK: SRMFilterBank | None = None
_TO_TENSOR = transforms.ToTensor()
# Optical Lab darkroom colormap: matte charcoal -> deep slate -> signal vermilion -> warm amber peak
_COLOR_STOPS = np.array([0.0, 0.35, 0.72, 1.0], dtype=np.float32)
_COLOR_RGB = np.array([[16, 19, 20], [38, 70, 96], [217, 72, 15], [253, 224, 71]], dtype=np.float32)

app = FastAPI(title="StegoGuard-AW Forensic Optical Lab", version="3.0.0")
pipeline = StegoGuardPipeline()


def _get_srm_bank() -> SRMFilterBank:
    """Returns the active detector's frozen 30-kernel SRM bank (or a CPU copy)."""
    global _SRM_BANK
    if _SRM_BANK is None:
        src = getattr(pipeline.detector.model, "srm", None)
        _SRM_BANK = (src if isinstance(src, SRMFilterBank) else SRMFilterBank()).eval()
    return _SRM_BANK


def _encode_png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _colorize_optical(norm: np.ndarray) -> np.ndarray:
    """Maps a [0, 1] 2D heatmap into the matte darkroom -> vermilion -> amber palette."""
    flat = np.clip(norm, 0.0, 1.0)
    rgb = np.stack([np.interp(flat, _COLOR_STOPS, _COLOR_RGB[:, c]) for c in range(3)], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _make_srm_residual_b64(decoded: Image.Image) -> str:
    """Runs the real 30-kernel SRM high-pass filter bank and encodes residual energy PNG."""
    arr = np.array(decoded.resize((DEFAULT_CONFIG.img_size, DEFAULT_CONFIG.img_size)), dtype=np.float32)
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    bank = _get_srm_bank()
    dev = next(bank.buffers()).device
    with torch.no_grad():
        mag = bank(x.to(dev)).abs().mean(dim=1)[0].cpu().numpy()
    lo, hi = np.percentile(mag, [2, 98])
    norm = (mag - lo) / max(1e-5, float(hi - lo))
    return _encode_png_b64(_colorize_optical(norm))


def _make_cdr_diff_b64(decoded: Image.Image, sanitized_bytes: bytes) -> str:
    """Computes amplified 32x |Original - Sanitized| RGB perturbation map."""
    with safe_max_pixels(DEFAULT_CONFIG.max_pixels), Image.open(io.BytesIO(sanitized_bytes)) as san_img:
        san = san_img.convert("RGB")
    if san.size != decoded.size:
        san = san.resize(decoded.size, Image.Resampling.BILINEAR)
    diff = np.abs(np.array(decoded, dtype=np.int16) - np.array(san, dtype=np.int16)) * 32
    return _encode_png_b64(np.clip(diff, 0, 255))


def _build_forensic_maps(raw: bytes, stage0_ok: bool, sanitized_bytes: bytes | None) -> dict[str, str | None]:
    """Safely produces original preview, real SRM residual map, and 32x CDR diff map."""
    out: dict[str, str | None] = {
        "original_b64": None,
        "original_mime": None,
        "srm_residual_b64": None,
        "cdr_diff_b64": None,
    }
    if not stage0_ok:
        return out
    with safe_max_pixels(DEFAULT_CONFIG.max_pixels):
        try:
            with Image.open(io.BytesIO(raw)) as img:
                decoded = ImageOps.exif_transpose(img).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError):
            return out
    out["original_mime"] = detect_image_mime(raw)
    out["original_b64"] = base64.b64encode(raw).decode("ascii")
    out["srm_residual_b64"] = _make_srm_residual_b64(decoded)
    if sanitized_bytes:
        out["cdr_diff_b64"] = _make_cdr_diff_b64(decoded, sanitized_bytes)
    return out


def _make_demo_base(freq: float = 7.0, phase: float = 0.0) -> Image.Image:
    """Generates a deterministic smooth 256x256 RGB synthetic wave scene."""
    y, x = np.mgrid[0:256, 0:256].astype(np.float32) / 255.0
    rgb = np.stack(
        [
            118 + 56 * np.sin(x * freq + phase) + 28 * np.cos(y * 11.0 - phase * 0.5),
            122 + 52 * np.cos(x * 5.0 + y * 9.0 + phase) + 24 * np.sin(y * 15.0),
            138 + 44 * np.sin((x + y) * 8.0 - phase) + 22 * np.cos(x * 13.0 + phase),
        ],
        axis=-1,
    )
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def _make_demo_image(kind: str) -> tuple[bytes, str, str]:
    """Generates deterministic in-memory demo images for one-click workbench testing."""
    base = _make_demo_base()
    buf = io.BytesIO()
    if kind == "clean":
        base.save(buf, format="PNG")
        return buf.getvalue(), "image/png", "sample_clean.png"
    if kind == "lsb":
        n_bytes = (256 * 256 * 3 * 4) // 80  # 0.4 bpp
        stego = encode_lsb_matching(base, make_payload(n_bytes), np.random.default_rng(42), bit_plane=0)
        stego.save(buf, format="PNG")
        return buf.getvalue(), "image/png", "sample_lsb_04bpp.png"
    if kind == "polyglot":
        base.save(buf, format="JPEG", quality=85, progressive=True)
        return buf.getvalue() + b"\x00HIDDEN_ARCHIVE_PK\x03\x04\xff\xd9", "image/jpeg", "sample_polyglot.jpg"
    raise HTTPException(status_code=404, detail="Unknown sample type")


@app.middleware("http")
async def security_headers_and_rate_limit(request: Request, call_next) -> Response:
    client_ip = request.client.host if request.client else "local"
    now = time.monotonic()
    with _RATE_LOCK:
        hits = _RATE_LOG[client_ip]
        while hits and now - hits[0] > 60.0:
            hits.popleft()
        if len(hits) >= DEFAULT_CONFIG.rate_limit_per_min:
            return JSONResponse({"detail": "Rate limit exceeded"}, status_code=429)
        hits.append(now)
    resp = await call_next(request)
    resp.headers["X-Content-Type-Options"] = "nosniff"
    resp.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; img-src 'self' data:"
    )
    return resp


async def _read_bounded(upload: UploadFile, limit: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while chunk := await upload.read(65536):
        total += len(chunk)
        if total > limit:
            raise HTTPException(status_code=413, detail=f"Upload exceeds {DEFAULT_CONFIG.max_file_mb} MB limit")
        chunks.append(chunk)
    return b"".join(chunks)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _INDEX_HTML


@app.get("/api/meta")
def meta() -> JSONResponse:
    return JSONResponse(
        {
            "model_label": pipeline.model_label(),
            "policy_mode": pipeline.config.policy_mode,
            "tau_low": pipeline.config.tau_low,
            "tau_high": pipeline.config.tau_high,
            "ood_threshold": round(pipeline.detector.ood_threshold, 3),
        }
    )


@app.get("/api/sample/{kind}")
def sample(kind: str) -> Response:
    data, mime, filename = _make_demo_image(kind)
    return Response(
        content=data,
        media_type=mime,
        headers={"Content-Disposition": f'inline; filename="{filename}"', "X-Sample-Filename": filename},
    )


@app.get("/api/monitor")
def monitor() -> JSONResponse:
    return JSONResponse(pipeline.pooled_monitor.snapshot())


@app.post("/api/simulate-covert")
def simulate_covert() -> JSONResponse:
    """Runs 25 varied synthetic PNGs with real 0.03 bpp LSB payloads through Stage 2 + Stage 4."""
    n_imgs = 25
    n_bytes = (256 * 256 * 3 * 3) // 800  # 0.03 bpp = 737 bytes
    payload = make_payload(n_bytes)
    last_res = None
    for i in range(n_imgs):
        base = _make_demo_base(freq=6.0 + (i % 5) * 1.1, phase=i * 0.45)
        stego = encode_lsb(base, payload, bit_plane=0)
        s2 = pipeline.detector.predict(_TO_TENSOR(stego).unsqueeze(0))
        last_res = pipeline.pooled_monitor.record("sim_attacker", s2.prob_stego)
    return JSONResponse(
        {
            "sender_id": "sim_attacker",
            "simulated": n_imgs,
            "bpp": 0.03,
            "alert": bool(last_res.alert) if last_res else False,
            "p_value": round(float(last_res.p_value), 8) if last_res else 1.0,
            "median_score": round(float(last_res.median_score), 4) if last_res else 0.0,
            "monitor": pipeline.pooled_monitor.snapshot(),
        }
    )


@app.get("/api/benchmarks")
def benchmarks() -> JSONResponse:
    if not BENCHMARK_JSON.is_file():
        return JSONResponse({"available": False, "detail": "results/benchmark_report.json not found"})
    try:
        data = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return JSONResponse({"available": False, "detail": f"Failed to load benchmark JSON: {e}"})
    return JSONResponse({"available": True, **data})


@app.post("/api/inspect")
async def inspect(
    sender_id: str = Form("default"),
    policy_mode: str = Form(""),
    file: UploadFile = File(...),
) -> JSONResponse:
    raw_mode = policy_mode.strip().lower()
    if raw_mode and raw_mode not in ("strict", "tiered"):
        raise HTTPException(status_code=400, detail="policy_mode must be 'strict' or 'tiered'")
    mode: Literal["strict", "tiered"] | None = raw_mode if raw_mode in ("strict", "tiered") else None  # type: ignore[assignment]
    raw = await _read_bounded(file, MAX_UPLOAD_BYTES)
    res = pipeline.inspect(raw, sender_id=sender_id[:64], policy_mode=mode)
    b64 = base64.b64encode(res.sanitized_bytes).decode("ascii") if res.sanitized_bytes else None
    maps = _build_forensic_maps(raw, res.stage0_ok, res.sanitized_bytes)
    return JSONResponse(
        {
            "tier": res.tier,
            "action": res.action,
            "policy_mode": res.policy_mode,
            "stage0_ok": res.stage0_ok,
            "stage1_flagged": res.stage1_flagged,
            "stage2_ran": res.stage2_ran,
            "prob_stego": res.prob_stego,
            "is_ood": res.is_ood,
            "energy_score": res.energy_score,
            "ssim": res.ssim,
            "psnr": res.psnr,
            "pooled_alert": res.pooled_alert,
            "pooled_p_value": res.pooled_p_value,
            "pooled_sample_count": res.pooled_sample_count,
            "pooled_median_score": res.pooled_median_score,
            "findings": list(res.findings),
            "latency_ms": res.latency_ms,
            "stage_latencies": {
                "s0": res.stage0_latency_ms,
                "s1": res.stage1_latency_ms,
                "s2": res.stage2_latency_ms,
                "s3": res.stage3_latency_ms,
            },
            "format": res.format,
            "width": res.width,
            "height": res.height,
            "file_bytes": len(raw),
            "filename": (file.filename or "upload")[:128],
            "model_label": pipeline.model_label(),
            "tau_low": pipeline.config.tau_low,
            "tau_high": pipeline.config.tau_high,
            "ood_threshold": round(pipeline.detector.ood_threshold, 3),
            "sanitized_b64": b64,
            "sanitized_mime": res.sanitized_mime,
            "edge_map": res.edge_map,
            "edge_map_label": res.edge_map_label,
            **maps,
        }
    )


@app.post("/api/verify")
async def verify(payload: dict) -> JSONResponse:
    b64_val = payload.get("b64")
    if not isinstance(b64_val, str) or len(b64_val) > MAX_VERIFY_B64_CHARS:
        raise HTTPException(status_code=400, detail="Invalid or oversized base64 payload")
    try:
        raw = base64.b64decode(b64_val, validate=True)
    except (ValueError, binascii.Error) as e:
        raise HTTPException(status_code=400, detail=f"Malformed base64: {e}") from e
    if not check_preflight(raw, DEFAULT_CONFIG).ok:
        raise HTTPException(status_code=400, detail="Invalid image payload")
    struct_flag = inspect_structural(raw, DEFAULT_CONFIG).flagged
    with safe_max_pixels(DEFAULT_CONFIG.max_pixels):
        try:
            with Image.open(io.BytesIO(raw)) as img:
                b0 = decode_lsb(img, len(MAGIC_PAYLOAD), bit_plane=0)
                b1 = decode_lsb(img, len(MAGIC_PAYLOAD), bit_plane=1)
        except (OSError, ValueError, Image.DecompressionBombError) as e:
            raise HTTPException(status_code=400, detail=f"Image decode failed: {e}") from e
    lsb0, lsb1 = b0 == MAGIC_PAYLOAD, b1 == MAGIC_PAYLOAD
    return JSONResponse(
        {
            "destroyed": not (struct_flag or lsb0 or lsb1),
            "struct_flagged": struct_flag,
            "lsb_bp0_found": lsb0,
            "lsb_bp1_found": lsb1,
            "bp0_ber": round(bit_error_rate(MAGIC_PAYLOAD, b0), 4),
            "bp1_ber": round(bit_error_rate(MAGIC_PAYLOAD, b1), 4),
        }
    )