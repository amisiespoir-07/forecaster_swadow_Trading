"""T2.2 scoring library. Every expected value has its arithmetic beside it: check it by hand."""

import math
import random

import pytest

from forecaster.scoring.metrics import (
    brier,
    calibration_buckets,
    ece,
    log_loss,
    mean_brier,
    mean_log_loss,
    skill_vs_baseline,
)


# ---- Brier: (p - y)^2 ----
@pytest.mark.parametrize(
    ("p", "y", "expected"),
    [
        (0.62, 1, 0.1444),  # (1 - 0.62)^2 = 0.38^2 = 0.1444 (the brief's example)
        (0.5, 0, 0.25),  # 0.5^2 = 0.25, the "always guess 0.5" score to beat
        (0.9, 0, 0.81),  # 0.9^2 = 0.81, confident and wrong
        (1.0, 1, 0.0),  # perfect
        (0.0, 1, 1.0),  # worst possible
    ],
)
def test_brier_hand_examples(p: float, y: int, expected: float) -> None:
    assert brier(p, y) == pytest.approx(expected)


def test_mean_brier() -> None:
    # [(0.8-1)^2, (0.3-0)^2] = [0.04, 0.09] -> mean 0.065
    assert mean_brier([0.8, 0.3], [1, 0]) == pytest.approx(0.065)


# ---- Log loss: -[y ln p + (1-y) ln(1-p)], p clamped to [eps, 1-eps] ----
@pytest.mark.parametrize(
    ("p", "y", "expected"),
    [
        (0.8, 1, 0.2231436),  # -ln(0.8) = 0.2231436
        (0.8, 0, 1.6094379),  # -ln(0.2) = 1.6094379
        (0.0, 1, 4.6051702),  # clamped to 0.01: -ln(0.01) = 4.6051702 (finite, not infinity)
        (1.0, 0, 4.6051702),  # clamped to 0.99: -ln(1 - 0.99) = -ln(0.01) = 4.6051702
        (1.0, 1, 0.0100503),  # clamped to 0.99: -ln(0.99) = 0.0100503
    ],
)
def test_log_loss_hand_examples(p: float, y: int, expected: float) -> None:
    assert log_loss(p, y) == pytest.approx(expected, abs=1e-6)


def test_log_loss_custom_eps() -> None:
    # eps = 0.001: -ln(0.001) = 6.9077553
    assert log_loss(0.0, 1, eps=0.001) == pytest.approx(6.9077553, abs=1e-6)


def test_mean_log_loss() -> None:
    # (-ln 0.8 + -ln 0.7) / 2 = (0.2231436 + 0.3566749) / 2 = 0.2899092
    assert mean_log_loss([0.8, 0.3], [1, 0]) == pytest.approx(0.2899092, abs=1e-6)


# ---- Calibration buckets and ECE ----
def test_calibration_buckets_hand_example() -> None:
    # bucket 1 [0.1, 0.2): p = 0.1, 0.1 -> mean_p 0.1, outcomes 0, 1 -> freq 0.5
    # bucket 9 [0.9, 1.0]: p = 0.9, 0.9 -> mean_p 0.9, outcomes 1, 1 -> freq 1.0
    b = calibration_buckets([0.1, 0.1, 0.9, 0.9], [0, 1, 1, 1], n=10)
    assert [(x.lo, x.count, x.mean_p, x.freq) for x in b] == [
        (pytest.approx(0.1), 2, pytest.approx(0.1), 0.5),
        (pytest.approx(0.9), 2, pytest.approx(0.9), 1.0),
    ]


def test_p_of_exactly_one_lands_in_last_bucket() -> None:
    (only,) = calibration_buckets([1.0], [1], n=10)
    assert only.lo == pytest.approx(0.9) and only.hi == pytest.approx(1.0)


def test_ece_hand_example() -> None:
    # weights 2/4 each: 0.5 * |0.1 - 0.5| + 0.5 * |0.9 - 1.0| = 0.5*0.4 + 0.5*0.1 = 0.25
    assert ece([0.1, 0.1, 0.9, 0.9], [0, 1, 1, 1]) == pytest.approx(0.25)


@pytest.mark.parametrize("seed", range(20))
def test_property_perfectly_calibrated_data_gives_ece_near_zero(seed: int) -> None:
    # Draw p uniformly, then the outcome is YES with exactly probability p: calibrated by design.
    rng = random.Random(seed)
    ps = [rng.random() for _ in range(20_000)]
    ys = [int(rng.random() < p) for p in ps]
    assert ece(ps, ys) < 0.02


@pytest.mark.parametrize("seed", range(5))
def test_property_overconfident_data_gives_high_ece(seed: int) -> None:
    # Same outcomes, but forecasts pushed toward 0/1: ECE must catch the overconfidence.
    rng = random.Random(seed)
    true_p = [rng.random() for _ in range(20_000)]
    ys = [int(rng.random() < p) for p in true_p]
    # stretched 3x away from 0.5: expected ECE is about 0.17, so 0.1 is a safe threshold
    overconfident = [min(1.0, max(0.0, 0.5 + 3 * (p - 0.5))) for p in true_p]
    assert ece(overconfident, ys) > 0.1


# ---- Skill vs baseline: 1 - BS_model / BS_baseline ----
def test_skill_vs_constant_baseline() -> None:
    # model BS 0.065 (see test_mean_brier); baseline 0.5 -> BS 0.25; 1 - 0.065/0.25 = 0.74
    assert skill_vs_baseline([0.8, 0.3], [1, 0], 0.5) == pytest.approx(0.74)


def test_skill_vs_market_prices() -> None:
    # market [0.6, 0.4]: BS = (0.16 + 0.16)/2 = 0.16; 1 - 0.065/0.16 = 0.59375
    assert skill_vs_baseline([0.8, 0.3], [1, 0], [0.6, 0.4]) == pytest.approx(0.59375)


def test_skill_is_negative_when_worse_than_baseline() -> None:
    # model [0.3, 0.8]: BS = (0.49 + 0.64)/2 = 0.565; 1 - 0.565/0.25 = -1.26
    assert skill_vs_baseline([0.3, 0.8], [1, 0], 0.5) == pytest.approx(-1.26)


# ---- Edge cases and bad input ----
def test_empty_input() -> None:
    assert calibration_buckets([], []) == []
    for fn in (mean_brier, mean_log_loss, ece):
        with pytest.raises(ValueError, match="empty"):
            fn([], [])
    with pytest.raises(ValueError, match="empty"):
        skill_vs_baseline([], [], 0.5)


@pytest.mark.parametrize(("p", "y"), [(-0.1, 1), (1.1, 0), (math.nan, 1), (0.5, 2), (0.5, -1)])
def test_invalid_values_rejected(p: float, y: int) -> None:
    with pytest.raises(ValueError):
        brier(p, y)
    with pytest.raises(ValueError):
        log_loss(p, y)


def test_mismatched_lengths_rejected() -> None:
    with pytest.raises(ValueError, match="length"):
        mean_brier([0.5, 0.5], [1])
    with pytest.raises(ValueError, match="length"):
        skill_vs_baseline([0.5], [1], [0.5, 0.5])


def test_zero_baseline_score_rejected() -> None:
    # A baseline that is already perfect leaves no room for skill: refuse instead of dividing by 0.
    with pytest.raises(ValueError, match="baseline"):
        skill_vs_baseline([0.9], [1], [1.0])


def test_bad_bucket_count_and_eps() -> None:
    with pytest.raises(ValueError):
        calibration_buckets([0.5], [1], n=0)
    with pytest.raises(ValueError):
        log_loss(0.5, 1, eps=0.6)
