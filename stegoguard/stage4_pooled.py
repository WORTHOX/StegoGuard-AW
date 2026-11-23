"""Stage 4: Asynchronous Pooled Behavioral Monitoring across Sender Streams."""

from collections import defaultdict, deque
from dataclasses import dataclass

from scipy.stats import mannwhitneyu


@dataclass(frozen=True, slots=True)
class PooledResult:
    """Stage 4 evaluation result for a sender."""

    alert: bool
    p_value: float
    sample_count: int
    median_score: float
    reason: str | None = None


class PooledMonitor:
    """Sliding-window statistical monitor detecting low-bpp pooled exfiltration."""

    def __init__(self, window_size: int = 50, min_samples: int = 20, p_threshold: float = 0.01) -> None:
        self.window_size = window_size
        self.min_samples = min_samples
        self.p_threshold = p_threshold
        self.sender_history: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=self.window_size))
        self.baseline_scores: deque[float] = deque(
            [0.05, 0.08, 0.04, 0.09, 0.06, 0.07, 0.03, 0.05, 0.11, 0.06] * 5, maxlen=200
        )

    def record(self, sender_id: str, score: float, is_baseline: bool = False) -> PooledResult:
        """Records inference score and computes Mann-Whitney U test."""
        if is_baseline:
            self.baseline_scores.append(score)
            return PooledResult(alert=False, p_value=1.0, sample_count=len(self.baseline_scores), median_score=score)

        history = self.sender_history[sender_id]
        history.append(score)
        n = len(history)
        if n < self.min_samples:
            return PooledResult(alert=False, p_value=1.0, sample_count=n, median_score=float(sum(history) / n))

        _, p_val = mannwhitneyu(list(history), list(self.baseline_scores), alternative="greater")
        med = float(sorted(history)[n // 2])
        alert = bool(p_val < self.p_threshold and med > 0.12)
        reason = f"Covert channel detected (p={p_val:.4e}, med={med:.3f})" if alert else None
        return PooledResult(alert=alert, p_value=float(p_val), sample_count=n, median_score=med, reason=reason)
