"""Tests for Stage 4 Pooled Monitor calibration/bounds and strict vs tiered pipeline policy."""

from pathlib import Path

from stegoguard.config import StegoGuardConfig
from stegoguard.pipeline import PipelineDecision, StegoGuardPipeline
from stegoguard.stage2_detector import DetectionResult
from stegoguard.stage4_pooled import PooledMonitor, PooledResult


class _StubDetector:
    def __init__(self, prob: float, is_ood: bool = False, base_scores: list[float] | None = None) -> None:
        self._prob = prob
        self._ood = is_ood
        self.val_clean_scores = base_scores or [0.50, 0.52, 0.54, 0.51, 0.53] * 8

    def predict(self, _tensor) -> DetectionResult:
        return DetectionResult(prob_stego=self._prob, energy_score=-1.0, is_ood=self._ood, latency_ms=0.5)


def test_stage4_uncalibrated_does_not_false_alert() -> None:
    mon = PooledMonitor(min_samples=20)
    for _ in range(25):
        res = mon.record("clean_user", 0.52)
        assert res.alert is False


def test_stage4_calibrated_baseline_clean_vs_covert_stream() -> None:
    base = [0.49, 0.50, 0.51, 0.52, 0.53] * 10
    mon = PooledMonitor(min_samples=20, baseline_scores=base)
    for _ in range(25):
        assert mon.record("benign_at_model_mean", 0.51).alert is False
    alerted = False
    for i in range(40):
        r = mon.record("covert_sender", 0.59 + (i % 4) * 0.01)
        assert isinstance(r, PooledResult)
        alerted = alerted or r.alert
    assert alerted is True


def test_stage4_lru_max_senders_bound() -> None:
    mon = PooledMonitor(max_senders=3)
    for i in range(10):
        mon.record(f"s{i}", 0.1)
    assert len(mon.sender_history) == 3
    assert "s9" in mon.sender_history and "s0" not in mon.sender_history


def test_pipeline_strict_tiered_and_fail_closed() -> None:
    cover_p = next(Path("data/smoke/cover").glob("*.png"))
    eof_p = next(Path("data/smoke/stego_structural").glob("*.jpg"))

    # Strict mode unconditionally sanitizes valid images
    p_strict = StegoGuardPipeline(config=StegoGuardConfig(policy_mode="strict"), detector=_StubDetector(0.05))
    dec_s = p_strict.inspect(cover_p)
    assert isinstance(dec_s, PipelineDecision)
    assert dec_s.tier == "TIER_2_SANITIZED_CDR"
    assert dec_s.sanitized_mime == "image/png"
    assert dec_s.edge_map_label == "Pixel Edge Map"

    # Tiered mode routes calibrated clean images to TIER_1_CLEAN
    p_tiered = StegoGuardPipeline(config=StegoGuardConfig(policy_mode="tiered"), detector=_StubDetector(0.05))
    assert p_tiered.inspect(cover_p).tier == "TIER_1_CLEAN"

    # Structural attack is quarantined in both modes and malformed bytes fail closed
    assert p_strict.inspect(eof_p).tier == "TIER_3_BLOCKED"
    assert p_strict.inspect(b"\x89PNG\r\n\x1a\n" + b"broken").tier == "TIER_3_BLOCKED"
