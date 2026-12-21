"""Scoring for binary forecasts. Pure functions, no LLM, no I/O (protected path, rule A4).

p is the forecast probability of YES in [0, 1]; y is the outcome, 1 for YES and 0 for NO.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_EPS = 0.01  # same clamp as forecasts themselves: [0.01, 0.99]


@dataclass(frozen=True)
class Bucket:
    lo: float
    hi: float
    count: int
    mean_p: float  # average forecast in the bucket
    freq: float  # share of YES outcomes in the bucket


def _check(p: float, y: int) -> None:
    if not 0.0 <= p <= 1.0:  # also rejects NaN, since NaN comparisons are False
        raise ValueError(f"probability must be in [0, 1], got {p!r}")
    if y not in (0, 1):
        raise ValueError(f"outcome must be 0 or 1, got {y!r}")


def _pairs(ps: Sequence[float], ys: Sequence[int]) -> list[tuple[float, int]]:
    if len(ps) != len(ys):
        raise ValueError(f"length mismatch: {len(ps)} forecasts, {len(ys)} outcomes")
    if not ps:
        raise ValueError("empty input: need at least one forecast")
    for p, y in zip(ps, ys, strict=True):
        _check(p, y)
    return list(zip(ps, ys, strict=True))


def brier(p: float, y: int) -> float:
    _check(p, y)
    return (p - y) ** 2


def log_loss(p: float, y: int, eps: float = DEFAULT_EPS) -> float:
    _check(p, y)
    if not 0.0 < eps < 0.5:
        raise ValueError(f"eps must be in (0, 0.5), got {eps!r}")
    p = min(max(p, eps), 1.0 - eps)
    return -math.log(p) if y == 1 else -math.log(1.0 - p)


def mean_brier(ps: Sequence[float], ys: Sequence[int]) -> float:
    pairs = _pairs(ps, ys)
    return sum(brier(p, y) for p, y in pairs) / len(pairs)


def mean_log_loss(ps: Sequence[float], ys: Sequence[int], eps: float = DEFAULT_EPS) -> float:
    pairs = _pairs(ps, ys)
    return sum(log_loss(p, y, eps) for p, y in pairs) / len(pairs)


def calibration_buckets(ps: Sequence[float], ys: Sequence[int], n: int = 10) -> list[Bucket]:
    """Equal-width buckets over [0, 1]; only non-empty buckets are returned. p = 1.0 goes last."""
    if n < 1:
        raise ValueError(f"need at least 1 bucket, got {n}")
    if not ps and not ys:
        return []
    groups: dict[int, list[tuple[float, int]]] = {}
    for p, y in _pairs(ps, ys):
        groups.setdefault(min(int(p * n), n - 1), []).append((p, y))
    return [
        Bucket(
            lo=i / n,
            hi=(i + 1) / n,
            count=len(g),
            mean_p=sum(p for p, _ in g) / len(g),
            freq=sum(y for _, y in g) / len(g),
        )
        for i, g in sorted(groups.items())
    ]


def ece(ps: Sequence[float], ys: Sequence[int], n: int = 10) -> float:
    """Expected calibration error: bucket-size-weighted average of |mean forecast - YES rate|."""
    total = len(_pairs(ps, ys))
    return sum(b.count / total * abs(b.mean_p - b.freq) for b in calibration_buckets(ps, ys, n))


def skill_vs_baseline(
    ps: Sequence[float], ys: Sequence[int], baseline: float | Sequence[float]
) -> float:
    """Brier skill score: 1 - BS_model / BS_baseline. Above 0 beats the baseline.

    baseline is one probability for every question (0.5, or the base rate), or one per
    question (for example the prediction-market price at the forecast's as_of time).
    """
    base = [baseline] * len(ps) if isinstance(baseline, int | float) else list(baseline)
    model_bs, base_bs = mean_brier(ps, ys), mean_brier(base, ys)
    if base_bs == 0:
        raise ValueError("baseline is already perfect (Brier 0), so skill is undefined")
    return 1.0 - model_bs / base_bs
