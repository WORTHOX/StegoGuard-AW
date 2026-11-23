"""Tests for Stage 4 Pooled Monitor and 3-Tier Policy Orchestrator."""

from pathlib import Path

from stegoguard.pipeline import PipelineDecision, StegoGuardPipeline
from stegoguard.stage4_pooled import PooledMonitor, PooledResult


def test_stage4_pooled_alert_on_covert_stream() -> None:
    monitor = PooledMonitor(min_samples=20)
    # Stream 25 low-bpp slightly elevated scores (e.g. 0.28-0.35)
    alert_triggered = False
    for i in range(25):
        res = monitor.record("covert_agent_07", score=0.30 + (i % 5) * 0.01)
        assert isinstance(res, PooledResult)
        if res.alert:
            alert_triggered = True
    assert alert_triggered is True, "Stage 4 failed to flag covert campaign!"


def test_stage4_clean_sender_no_alert() -> None:
    monitor = PooledMonitor(min_samples=20)
    for _ in range(25):
        res = monitor.record("benign_user", score=0.06)
        assert res.alert is False


def test_pipeline_structural_tier3_block() -> None:
    pipeline = StegoGuardPipeline()
    eof_path = next(Path("data/smoke/stego_structural").glob("*.jpg"))
    dec = pipeline.inspect(eof_path, sender_id="test_actor")
    assert isinstance(dec, PipelineDecision)
    assert dec.tier == "TIER_3_BLOCKED"
    assert dec.action == "QUARANTINE"
    assert dec.stage1_flagged is True
    assert dec.heatmap is not None


def test_pipeline_clean_or_cdr_allowed() -> None:
    pipeline = StegoGuardPipeline()
    cover_path = next(Path("data/smoke/cover").glob("*.png"))
    dec = pipeline.inspect(cover_path, sender_id="benign_actor")
    assert dec.tier in ("TIER_1_CLEAN", "TIER_2_SANITIZED_CDR")
    assert dec.action in ("ALLOW", "SANITIZE")
    assert dec.sanitized_bytes is not None
    assert dec.latency_ms > 0.0
