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
