"""StegoGuard-AW Live Demo Application (FastAPI)."""

import base64
import io

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image

from scripts.make_smoke_dataset import MAGIC_PAYLOAD, decode_lsb
from stegoguard.pipeline import StegoGuardPipeline
from stegoguard.stage1_structural import inspect_structural

app = FastAPI(title="StegoGuard-AW Demo Gateway", version="1.0.0")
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
pre{background:#0d1117;padding:10px;border-radius:6px;overflow:auto}
</style></head><body>
<h1>🛡️ StegoGuard-AW Active-Warden Demo Gateway</h1>
<p>Defense-in-depth image steganalysis, OOD uncertainty gating, & Active CDR</p>
<div class='card'>
  <form id='f' onsubmit='ev(event)'>
    <label>Sender ID: <input type='text' id='s' value='analyst_01'></label>
    <label style='margin-left:12px'>Image: <input type='file' id='i' required></label>
    <button type='submit' style='margin-left:12px'>Inspect Image</button>
  </form>
</div>
<div id='res' class='card' style='display:none'></div>
<script>
async function ev(e){
  e.preventDefault();
  let fd=new FormData();
  fd.append('sender_id',document.getElementById('s').value);
  fd.append('file',document.getElementById('i').files[0]);
  let r=await fetch('/api/inspect',{method:'POST',body:fd});
  let d=await r.json();
  let bClass=d.tier==='TIER_1_CLEAN'?'green':(d.tier==='TIER_2_SANITIZED_CDR'?'amber':'red');
  let h=`<h3>Verdict: <span class='badge ${bClass}'>${d.tier} &rarr; ${d.action}</span></h3>`;
  h+=`<p><b>Latency:</b> ${d.latency_ms.toFixed(2)} ms | <b>Prob Stego:</b> ${(d.prob_stego*100).toFixed(1)}% | <b>OOD:</b> ${d.is_ood}</p>`;
  h+=`<p><b>Stage 4 Pooled Alert:</b> ${d.pooled_alert?'<span class="badge red">ALERT</span>':'Normal'}</p>`;
  if(d.findings.length) h+=`<p><b>Findings:</b> ${d.findings.join('; ')}</p>`;
  if(d.sanitized_b64){
    h+=`<p><b>CDR Fidelity:</b> SSIM = ${d.ssim?.toFixed(4)||'N/A'} | PSNR = ${d.psnr?.toFixed(2)||'N/A'} dB</p>`;
    h+=`<img src='data:image/png;base64,${d.sanitized_b64}' style='max-width:200px;border-radius:4px'><br>`;
    h+=`<button onclick='ver("${d.sanitized_b64}")' style='margin-top:8px'>Verify Payload Neutralized</button><span id='v_out' style='margin-left:8px'></span>`;
  }
  let div=document.getElementById('res');div.innerHTML=h;div.style.display='block';
}
async function ver(b64){
  let r=await fetch('/api/verify',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({b64:b64})});
  let res=await r.json();
  document.getElementById('v_out').innerHTML=res.destroyed?'<span class="badge green">VERIFIED DESTROYED (PSR=0%)</span>':'<span class="badge red">PAYLOAD DETECTED</span>';
}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE


@app.post("/api/inspect")
async def inspect(sender_id: str = Form("default"), file: UploadFile = File(...)) -> JSONResponse:
    raw = await file.read()
    res = pipeline.inspect(raw, sender_id=sender_id)
    b64 = base64.b64encode(res.sanitized_bytes).decode("ascii") if res.sanitized_bytes else None
    return JSONResponse(
        {
            "tier": res.tier,
            "action": res.action,
            "prob_stego": res.prob_stego,
            "is_ood": res.is_ood,
            "ssim": res.ssim,
            "psnr": res.psnr,
            "pooled_alert": res.pooled_alert,
            "findings": list(res.findings),
            "latency_ms": res.latency_ms,
            "sanitized_b64": b64,
        }
    )


@app.post("/api/verify")
async def verify(payload: dict) -> JSONResponse:
    raw = base64.b64decode(payload["b64"])
    struct_flag = inspect_structural(raw).flagged
    with Image.open(io.BytesIO(raw)) as img:
        lsb_match = decode_lsb(img, len(MAGIC_PAYLOAD)) == MAGIC_PAYLOAD
    return JSONResponse({"destroyed": not (struct_flag or lsb_match)})
