"""Stage 4: Bounded Thread-Safe Pooled Behavioral Monitor across Sender Streams."""

import threading
from collections import OrderedDict, deque
from collections.abc import Iterable
from dataclasses import dataclass

from scipy.stats import mannwhitneyu

from stegoguard.config import DEFAULT_CONFIG


@dataclass(frozen=True, slots=True)
class PooledResult:
    """Stage 4 evaluation result for a sender."""

    alert: bool
    p_value: float
    sample_count: int
    median_score: float
    reason: str | None = None


class PooledMonitor:
    """LRU-bounded sliding-window Mann-Whitney U monitor for low-bpp covert channels."""

    def __init__(
        self,
        window_size: int = 50,
        min_samples: int = 20,
        p_threshold: float = 0.01,
        max_senders: int = DEFAULT_CONFIG.max_senders,
        baseline_scores: Iterable[float] | None = None,
    ) -> None:
        self.window_size = window_size
        self.min_samples = min_samples
        self.p_threshold = p_threshold
        self.max_senders = max(1, max_senders)
        self._lock = threading.Lock()
        self.sender_history: OrderedDict[str, deque[float]] = OrderedDict()
        self.baseline_scores: deque[float] = deque(maxlen=500)
        if baseline_scores is not None:
            self.set_baseline(baseline_scores)

    def set_baseline(self, scores: Iterable[float]) -> None:
        """Replaces the clean baseline score buffer from calibrated validation outputs."""
        with self._lock:
            self.baseline_scores.clear()
            self.baseline_scores.extend(float(s) for s in scores)

    def record(self, sender_id: str, score: float, is_baseline: bool = False) -> PooledResult:
        """Records a Stage 2 score and runs one-sided Mann-Whitney U when calibrated."""
        with self._lock:
            if is_baseline:
                self.baseline_scores.append(float(score))
                return PooledResult(
                    alert=False, p_value=1.0, sample_count=len(self.baseline_scores), median_score=float(score)
                )

            history = self.sender_history.get(sender_id)
            if history is None:
                while len(self.sender_history) >= self.max_senders:
                    self.sender_history.popitem(last=False)
                history = deque(maxlen=self.window_size)
                self.sender_history[sender_id] = history
            else:
                self.sender_history.move_to_end(sender_id)

            history.append(float(score))
            n = len(history)
            if len(self.baseline_scores) < 10:
                return PooledResult(
                    alert=False,
                    p_value=1.0,
                    sample_count=n,
                    median_score=float(sum(history) / n),
                    reason="Baseline uncalibrated",
                )
            if n < self.min_samples:
                return PooledResult(alert=False, p_value=1.0, sample_count=n, median_score=float(sum(history) / n))

            base_list = list(self.baseline_scores)
            hist_list = list(history)

        _, p_val = mannwhitneyu(hist_list, base_list, alternative="greater")
        med = float(sorted(hist_list)[n // 2])
        base_med = float(sorted(base_list)[len(base_list) // 2])
        alert = bool(p_val < self.p_threshold and med > base_med + 0.05)
        reason = f"Covert channel detected (p={p_val:.4e}, med={med:.3f}, base={base_med:.3f})" if alert else None
        return PooledResult(alert=alert, p_value=float(p_val), sample_count=n, median_score=med, reason=reason)

    def snapshot(self) -> dict[str, object]:
        """Returns a thread-safe telemetry snapshot of the baseline and all tracked senders."""
        with self._lock:
            base_list = list(self.baseline_scores)
            items = [(sid, list(hist)) for sid, hist in reversed(self.sender_history.items())]

        base_med = float(sorted(base_list)[len(base_list) // 2]) if base_list else 0.0
        calibrated = len(base_list) >= 10
        senders: list[dict[str, object]] = []
        for sid, hist in items:
            n = len(hist)
            med = float(sorted(hist)[n // 2]) if n else 0.0
            if calibrated and n >= self.min_samples:
                _, pv = mannwhitneyu(hist, base_list, alternative="greater")
                p_val = float(pv)
                alert = bool(p_val < self.p_threshold and med > base_med + 0.05)
            else:
                p_val, alert = 1.0, False
            senders.append(
                {
                    "sender_id": sid,
                    "sample_count": n,
                    "median_score": round(med, 4),
                    "p_value": round(p_val, 8),
                    "alert": alert,
                }
            )
        senders.sort(key=lambda r: (not bool(r["alert"]), float(r["p_value"])))  # type: ignore[arg-type]
        return {
            "baseline_n": len(base_list),
            "baseline_median": round(base_med, 4),
            "calibrated": calibrated,
            "p_threshold": self.p_threshold,
            "min_samples": self.min_samples,
            "window_size": self.window_size,
            "senders": senders,
        }
