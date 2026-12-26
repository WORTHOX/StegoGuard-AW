"""Security and API regression tests for the hardened FastAPI gateway."""

import base64
import io

from fastapi.testclient import TestClient
from PIL import Image

import app as web_app


def test_index_escapes_html_and_sets_security_headers() -> None:
    client = TestClient(web_app.app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "innerHTML" not in resp.text
    assert "textContent" in resp.text
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert "Content-Security-Policy" in resp.headers
    assert "Skipped (Blocked at Stage 1)" in resp.text


def test_meta_and_live_samples_across_policies() -> None:
    client = TestClient(web_app.app)
    meta = client.get("/api/meta")
    assert meta.status_code == 200
    assert "CompactSRMNet" in meta.json()["model_label"]

    clean_s = client.get("/api/sample/clean")
    assert clean_s.status_code == 200 and clean_s.headers["content-type"] == "image/png"
    res_tiered = client.post(
        "/api/inspect",
        data={"sender_id": "s_clean", "policy_mode": "tiered"},
        files={"file": ("sample_clean.png", clean_s.content, "image/png")},
    )
    assert res_tiered.status_code == 200
    bt = res_tiered.json()
    assert bt["tier"] == "TIER_1_CLEAN"
    assert bt["srm_residual_b64"] and bt["cdr_diff_b64"] and bt["original_b64"]

    lsb_s = client.get("/api/sample/lsb")
    assert lsb_s.status_code == 200
    res_lsb = client.post(
        "/api/inspect",
        data={"sender_id": "s_lsb", "policy_mode": "strict"},
        files={"file": ("sample_lsb.png", lsb_s.content, "image/png")},
    )
    assert res_lsb.status_code == 200
    bl = res_lsb.json()
    assert bl["tier"] == "TIER_2_SANITIZED_CDR" and bl["prob_stego"] >= 0.85
    ver = client.post("/api/verify", json={"b64": bl["sanitized_b64"]})
    assert ver.status_code == 200 and ver.json()["destroyed"] is True
    assert 0.3 <= ver.json()["bp0_ber"] <= 0.7

    poly_s = client.get("/api/sample/polyglot")
    assert poly_s.status_code == 200 and poly_s.headers["content-type"] == "image/jpeg"
    res_poly = client.post(
        "/api/inspect",
        data={"sender_id": "s_poly", "policy_mode": "strict"},
        files={"file": ("sample_polyglot.jpg", poly_s.content, "image/jpeg")},
    )
    bp = res_poly.json()
    assert bp["tier"] == "TIER_3_BLOCKED" and bp["stage1_flagged"] is True and bp["stage2_ran"] is False
    assert bp["prob_stego"] == 0.0 and bp["cdr_diff_b64"] is None

    assert client.get("/api/sample/nonexistent").status_code == 404
    bad_mode = client.post(
        "/api/inspect",
        data={"policy_mode": "invalid"},
        files={"file": ("a.png", clean_s.content, "image/png")},
    )
    assert bad_mode.status_code == 400


def test_monitor_covert_simulation_and_benchmarks() -> None:
    client = TestClient(web_app.app)
    page = client.get("/")
    assert page.status_code == 200
    assert "Sender Monitor" in page.text and "Benchmarks" in page.text and "Pipeline" in page.text
    assert "HOTKEYS:" in page.text

    mon0 = client.get("/api/monitor")
    assert mon0.status_code == 200 and mon0.json()["baseline_n"] >= 10

    sim = client.post("/api/simulate-covert")
    assert sim.status_code == 200
    sd = sim.json()
    assert sd["sender_id"] == "sim_attacker" and sd["simulated"] == 25
    assert sd["alert"] is True and sd["p_value"] < 0.01

    bench = client.get("/api/benchmarks")
    assert bench.status_code == 200
    bd = bench.json()
    assert bd["available"] is True
    assert "lsb_match (all)" in bd["detection"]
    assert "baseline_srnet" in bd["detection"]["lsb_match (all)"]


def test_inspect_jpeg_returns_jpeg_mime_and_oversized_rejected() -> None:
    client = TestClient(web_app.app)
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (80, 120, 160)).save(buf, format="JPEG", quality=85)
    resp = client.post(
        "/api/inspect",
        data={"sender_id": "<script>alert(1)</script>"},
        files={"file": ("a.jpg", buf.getvalue(), "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["sanitized_mime"] == "image/jpeg"
    assert body["edge_map_label"] == "Pixel Edge Map"

    orig_limit = web_app.MAX_UPLOAD_BYTES
    web_app.MAX_UPLOAD_BYTES = 100
    try:
        too_big = client.post("/api/inspect", files={"file": ("big.jpg", b"x" * 200, "image/jpeg")})
        assert too_big.status_code == 413
    finally:
        web_app.MAX_UPLOAD_BYTES = orig_limit


def test_stage1_block_reports_stage2_skipped() -> None:
    client = TestClient(web_app.app)
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (80, 120, 160)).save(buf, format="JPEG", quality=85)
    resp = client.post(
        "/api/inspect",
        files={"file": ("poly.jpg", buf.getvalue() + b"TAIL\xff\xd9", "image/jpeg")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["tier"] == "TIER_3_BLOCKED"
    assert body["stage1_flagged"] is True
    assert body["stage2_ran"] is False
    assert body["prob_stego"] == 0.0


def test_verify_endpoint_rejects_bad_payload_with_400() -> None:
    client = TestClient(web_app.app)
    assert client.post("/api/verify", json={"b64": "not-valid-base64!!!"}).status_code == 400
    bad_img = base64.b64encode(b"not an image").decode("ascii")
    assert client.post("/api/verify", json={"b64": bad_img}).status_code == 400
