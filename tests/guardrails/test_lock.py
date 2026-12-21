"""T2.3 lock and verify (guardrail suite C5: never skip these)."""

import hashlib
import math
from datetime import UTC, datetime, timedelta, timezone

import pytest

from forecaster.lock.canonical import canonical_json, record_hash, verify


def sample() -> dict[str, object]:
    return {
        "question_id": "q-0001",
        "p": 0.62,
        "rationale": "Polls lean YES; café owners agree.",
        "model": "qwen3:8b",
        "prompt_version": "v1",
        "as_of": datetime(2026, 11, 20, 0, 0, tzinfo=UTC),
        "locked_at": datetime(2026, 11, 20, 0, 5, tzinfo=UTC),
        "key_evidence_ids": ["doc_1", "doc_7"],
    }


# Golden values: if either changes, every published forecast hash breaks. Don't "fix" them.
GOLDEN_JSON = (
    '{"as_of":"2026-11-20T00:00:00.000000Z","key_evidence_ids":["doc_1","doc_7"],'
    '"locked_at":"2026-11-20T00:05:00.000000Z","model":"qwen3:8b","p":0.62,'
    '"prompt_version":"v1","question_id":"q-0001",'
    '"rationale":"Polls lean YES; café owners agree."}'
).encode()
GOLDEN_SHA256 = "4d69c4cd53bd255eb2559d5065d3d5481665029adf93e0172557748ebcf0dc9d"


def test_known_sha256_vector() -> None:
    # sha256('{"a":1}'), checkable with any sha256 tool
    assert record_hash({"a": 1}) == (
        "015abd7f5cc57a2dd94b7590f04ad8084273905ee33ec5cebeae62276a97f862"
    )


def test_golden_record_is_stable() -> None:
    assert canonical_json(sample()) == GOLDEN_JSON
    assert record_hash(sample()) == GOLDEN_SHA256


def test_key_order_does_not_matter() -> None:
    assert record_hash(dict(reversed(list(sample().items())))) == record_hash(sample())


def test_verify_accepts_untouched_record() -> None:
    assert verify(sample(), record_hash(sample()))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("p", 0.63),  # one digit of the probability
        ("rationale", "Polls lean YES; café owners agree!"),  # one character
        ("locked_at", datetime(2026, 11, 20, 0, 5, 1, tzinfo=UTC)),  # one second later
        ("key_evidence_ids", ["doc_1"]),  # evidence removed
    ],
)
def test_one_change_makes_verify_fail(field: str, value: object) -> None:
    published = record_hash(sample())
    tampered = sample() | {field: value}
    assert not verify(tampered, published)


def test_one_byte_change_in_stored_json_is_detected() -> None:
    published = record_hash(sample())
    stored = bytearray(canonical_json(sample()))
    stored[stored.index(b"0.62") + 3] = ord("3")  # 0.62 -> 0.63 directly in the bytes
    assert hashlib.sha256(bytes(stored)).hexdigest() != published


def test_timezone_is_normalised_to_utc() -> None:
    sgt = timezone(timedelta(hours=8))
    same_instant = sample() | {"locked_at": datetime(2026, 11, 20, 8, 5, tzinfo=sgt)}
    assert record_hash(same_instant) == record_hash(sample())


def test_naive_datetime_is_rejected() -> None:
    with pytest.raises(ValueError, match="timezone"):
        canonical_json({"locked_at": datetime(2026, 11, 20, 0, 5)})


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nan_and_infinity_are_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        canonical_json({"p": bad})


@pytest.mark.parametrize("bad", [{1, 2}, b"bytes", object()])
def test_non_json_types_are_rejected(bad: object) -> None:
    with pytest.raises(TypeError):
        canonical_json({"x": bad})
