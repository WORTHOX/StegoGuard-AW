"""StegoGuard-AW Live Demo Gateway (FastAPI, hardened against XSS, DoS, and bad MIME)."""

import base64
import binascii
import io
import threading
import time
from collections import defaultdict, deque

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from PIL import Image

from stegoguard.config import DEFAULT_CONFIG
from stegoguard.pipeline import StegoGuardPipeline
from stegoguard.stage0_preflight import check_preflight, safe_max_pixels
from stegoguard.stage1_structural import inspect_structural
from stegoguard.stego_utils import MAGIC_PAYLOAD, decode_lsb

MAX_UPLOAD_BYTES = DEFAULT_CONFIG.max_file_mb * 1024 * 1024
MAX_VERIFY_B64_CHARS = (MAX_UPLOAD_BYTES * 4) // 3 + 1024
_RATE_LOCK = threading.Lock()
_RATE_LOG: dict[str, deque[float]] = defaultdict(deque)

app = FastAPI(title="StegoGuard-AW Demo Gateway", version="2.0.0")
pipeline = StegoGuardPipeline()

HTML_PAGE = """<!DOCTYPE html>
<html><head><title>StegoGuard-AW Gateway</title><meta charset='utf-8'>
<style>
body{font-family:-apple-system,sans-serif;max-width:850px;margin:30px auto;padding:0 20px;background:#0d1117;color:#c9d1d9}
h1{color:#58a6ff;margin-bottom:4px}.card{background:#161b22;padding:20px;border-radius:8px;border:1px solid #30363d;margin-top:16px}
input,button{padding:8px 12px;border-radius:6px;border:1px solid #30363d;background:#21262d;color:#c9d1d9}
button{cursor:pointer;background:#238636;color:#fff;border:none;font-weight:600}button:hover{background:#2ea043}
.badge{padding:4px 8px;border-radius:4px;font-weight:bold;display:inline-block}
.green{background:#238636}.amber{background:#d29922;color:#000}.red{background:#da3633}
</style></head><body>
<h1>StegoGuard-AW Active-Warden Gateway</h1>
<p>Canonical CDR security boundary, structural parser checks, SRM telemetry, and pooled C2 monitoring</p>
<div class='card'>
  <form id='f'>
    <label>Sender ID: <input type='text' id='s' value='analyst_01' maxlength='64'></label>
    <label style='margin-left:12px'>Image: <input type='file' id='i' accept='.png,.jpg,.jpeg' required></label>
    <button type='submit' style='margin-left:12px'>Inspect Image</button>
  </form>
</div>
<div id='res' class='card' style='display:none'></div>
<script>
function mk(tag, cls, txt){const el=document.createElement(tag);if(cls)el.className=cls;if(txt!==undefined)el.textContent=String(txt);return el;}
function line(lbl, val){const p=document.createElement('p');p.appendChild(mk('b','',lbl+': '));p.appendChild(document.createTextNode(String(val)));return p;}
document.getElementById('f').addEventListener('submit', async (e)=>{
  e.preventDefault();
  const fd=new FormData();
  fd.append('sender_id', document.getElementById('s').value);
  fd.append('file', document.getElementById('i').files[0]);
  const r=await fetch('/api/inspect',{method:'POST',body:fd});
  const d=await r.json();
  const box=document.getElementById('res'); box.replaceChildren(); box.style.display='block';
  if(!r.ok){box.appendChild(mk('p','badge red', d.detail||'Request rejected'));return;}
  const h=document.createElement('h3'); h.appendChild(document.createTextNode('Verdict: '));
  const bc=d.tier==='TIER_1_CLEAN'?'green':(d.tier==='TIER_2_SANITIZED_CDR'?'amber':'red');
  h.appendChild(mk('span','badge '+bc, d.tier+' -> '+d.action)); box.appendChild(h);
  box.appendChild(line('Policy / Latency', d.policy_mode+' | '+d.latency_ms.toFixed(2)+' ms'));
  const s2txt=!d.stage2_ran
    ?(d.stage1_flagged?'Skipped (Blocked at Stage 1)':(!d.stage0_ok?'Skipped (Blocked at Stage 0)':'Skipped (Decode failed)'))
    :('Prob Stego '+(d.prob_stego*100).toFixed(1)+'% | OOD '+d.is_ood);
  box.appendChild(line('Stage 2 Telemetry', s2txt));
  box.appendChild(line('Stage 4 Pooled Alert', d.pooled_alert?'ALERT':'Normal'));
  if(d.findings && d.findings.length){box.appendChild(line('Findings', d.findings.join('; ')));}
  if(d.sanitized_b64 && d.sanitized_mime){
    box.appendChild(line('CDR Fidelity', 'SSIM '+(d.ssim??0).toFixed(4)+' | PSNR '+(d.psnr??0).toFixed(2)+' dB'));
    const img=document.createElement('img'); img.src='data:'+d.sanitized_mime+';base64,'+d.sanitized_b64; img.style.maxWidth='240px'; box.appendChild(img);
    const br=document.createElement('br'); box.appendChild(br);
    const btn=mk('button','','Verify Payload Neutralized'); btn.style.marginTop='8px';
    const out=mk('span',''); out.style.marginLeft='8px';
    btn.addEventListener('click', async ()=>{
      const vr=await fetch('/api/verify',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({b64:d.sanitized_b64})});
      const vd=await vr.json();
      out.className=vd.destroyed?'badge green':'badge red';
      out.textContent=vd.destroyed?'VERIFIED DESTROYED (bp0+bp1+struct=0%)':'PAYLOAD OR ERROR DETECTED';
    });
    box.appendChild(btn); box.appendChild(out);
  }
});
</script></body></html>"""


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
        "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:"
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
    return HTML_PAGE


@app.post("/api/inspect")
async def inspect(sender_id: str = Form("default"), file: UploadFile = File(...)) -> JSONResponse:
    raw = await _read_bounded(file, MAX_UPLOAD_BYTES)
    res = pipeline.inspect(raw, sender_id=sender_id[:64])
    b64 = base64.b64encode(res.sanitized_bytes).decode("ascii") if res.sanitized_bytes else None
    return JSONResponse(
        {
            "tier": res.tier,
            "action": res.action,
            "policy_mode": pipeline.config.policy_mode,
            "stage0_ok": res.stage0_ok,
            "stage1_flagged": res.stage1_flagged,
            "stage2_ran": res.stage2_ran,
            "prob_stego": res.prob_stego,
            "is_ood": res.is_ood,
            "ssim": res.ssim,
            "psnr": res.psnr,
            "pooled_alert": res.pooled_alert,
            "findings": list(res.findings),
            "latency_ms": res.latency_ms,
            "sanitized_b64": b64,
            "sanitized_mime": res.sanitized_mime,
            "edge_map": res.edge_map,
            "edge_map_label": res.edge_map_label,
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
                lsb0 = decode_lsb(img, len(MAGIC_PAYLOAD), bit_plane=0) == MAGIC_PAYLOAD
                lsb1 = decode_lsb(img, len(MAGIC_PAYLOAD), bit_plane=1) == MAGIC_PAYLOAD
        except (OSError, ValueError, Image.DecompressionBombError) as e:
            raise HTTPException(status_code=400, detail=f"Image decode failed: {e}") from e
    return JSONResponse({"destroyed": not (struct_flag or lsb0 or lsb1)})
