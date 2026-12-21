"""T2.3 lock a forecast into the append-only table, and re-check it later (protected, A4).

The hash covers every stored field except id and sha256 itself, so changing any one of
them, even by a byte or a microsecond, makes verify_forecast return False.
"""

import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Connection, text

from forecaster.lock.canonical import record_hash, verify

P_MIN, P_MAX = 0.01, 0.99
FIELDS = (
    "question_id",
    "p",
    "rationale",
    "model",
    "prompt_version",
    "as_of",
    "locked_at",
    "evidence_snapshot_id",
    "trace_id",
)


@dataclass(frozen=True)
class LockedForecast:
    id: int
    sha256: str


def clamp(p: float) -> float:
    if not math.isfinite(p):
        raise ValueError(f"probability must be finite, got {p}")
    return min(max(p, P_MIN), P_MAX)


def lock_forecast(
    conn: Connection,
    *,
    question_id: str,
    p: float,
    rationale: str,
    model: str,
    prompt_version: str,
    as_of: datetime,
    locked_at: datetime | None = None,
    evidence_snapshot_id: int | None = None,
    trace_id: int | None = None,
) -> LockedForecast:
    # shortcut: sync SQLAlchemy Connection; move to async when the API needs it (Phase 6).
    record: dict[str, Any] = {
        "question_id": question_id,
        "p": clamp(p),
        "rationale": rationale,
        "model": model,
        "prompt_version": prompt_version,
        "as_of": as_of,
        "locked_at": locked_at or datetime.now(UTC),
        "evidence_snapshot_id": evidence_snapshot_id,
        "trace_id": trace_id,
    }
    sha = record_hash(record)  # also rejects naive datetimes before anything is written
    new_id = conn.execute(
        text(
            f"INSERT INTO forecasts ({', '.join(FIELDS)}, sha256) "  # noqa: S608 (fixed names)
            f"VALUES ({', '.join(':' + f for f in FIELDS)}, :sha256) RETURNING id"
        ),
        {**record, "sha256": sha},
    ).scalar_one()
    return LockedForecast(id=new_id, sha256=sha)


def verify_forecast(conn: Connection, forecast_id: int) -> bool:
    """True only if the stored row still hashes to the sha256 written when it was locked."""
    row = (
        conn.execute(
            text(f"SELECT {', '.join(FIELDS)}, sha256 FROM forecasts WHERE id = :id"),  # noqa: S608
            {"id": forecast_id},
        )
        .mappings()
        .one_or_none()
    )
    if row is None:
        raise LookupError(f"no forecast with id {forecast_id}")
    return verify({f: row[f] for f in FIELDS}, row["sha256"])
