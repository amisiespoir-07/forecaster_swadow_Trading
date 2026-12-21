"""Canonical JSON and sha256 for locked forecasts (protected path, rule A4).

The same record must hash to the same value on every machine, forever, so anyone can
re-check a published forecast. Rules:
  - keys sorted, no whitespace, UTF-8 (non-ASCII kept as-is)
  - floats use Python's shortest round-trip form (0.62 -> "0.62"); NaN/Infinity rejected
  - datetimes must carry a timezone and are written in UTC as 2026-11-20T00:05:00.000000Z
  - anything else non-JSON (sets, bytes, objects) is rejected, never silently converted
"""

import hashlib
import hmac
import json
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any


def _default(o: object) -> str:
    if isinstance(o, datetime):
        if o.tzinfo is None or o.utcoffset() is None:
            raise ValueError(f"datetime must have a timezone, got naive {o.isoformat()}")
        return o.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    raise TypeError(f"cannot canonicalise {type(o).__name__}")


def canonical_json(record: Mapping[str, Any]) -> bytes:
    return json.dumps(
        record,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
        default=_default,
    ).encode("utf-8")


def record_hash(record: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical_json(record)).hexdigest()


def verify(record: Mapping[str, Any], expected_sha256: str) -> bool:
    """True only if the record still hashes to the value published at lock time."""
    return hmac.compare_digest(record_hash(record), expected_sha256)
