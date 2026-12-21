"""T2.1 schema guardrails (C5). Runs against a separate forecaster_test database.

Locally these skip if Postgres isn't running (`make up`). In CI they must run: a missing
database is a failure there, never a skip.
"""

import hashlib
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError

from forecaster.api import create_app
from forecaster.config import Settings
from forecaster.lock.store import LockedForecast, lock_forecast, verify_forecast

# render_as_string(hide_password=False): str(URL) masks the password as "***".
TEST_URL = os.environ.get("FORECASTER_TEST_DATABASE_URL") or (
    make_url(Settings(_env_file=None).database_url)  # type: ignore[call-arg]
    .set(database="forecaster_test")
    .render_as_string(hide_password=False)
)


def alembic_cfg(url: str) -> Config:
    cfg = Config("alembic.ini")
    cfg.attributes["database_url"] = url
    cfg.attributes["configure_logger"] = False
    return cfg


@pytest.fixture(scope="module")
def engine() -> Iterator[Engine]:
    url = make_url(TEST_URL)
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as c:
            exists = c.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :d"), {"d": url.database}
            ).scalar()
            if not exists:
                c.execute(text(f'CREATE DATABASE "{url.database}"'))
    except (OperationalError, InterfaceError) as e:
        if os.environ.get("CI"):
            pytest.fail(f"CI must run the schema guardrails, but Postgres is unreachable: {e}")
        pytest.skip("Postgres not running locally: start it with `make up`")
    finally:
        admin.dispose()
    cfg = alembic_cfg(TEST_URL)
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    eng = create_engine(TEST_URL)
    yield eng
    eng.dispose()


T0 = datetime(2026, 11, 20, 0, 0, tzinfo=UTC)
T1 = datetime(2026, 11, 20, 0, 5, tzinfo=UTC)


def add_question(engine: Engine, qid: str) -> None:
    with engine.begin() as c:
        c.execute(
            text(
                "INSERT INTO questions (id, text, resolution_rule, close_at) "
                "VALUES (:id, 'Q?', 'Resolves YES if ...', :t) ON CONFLICT DO NOTHING"
            ),
            {"id": qid, "t": T1},
        )


def add_forecast(engine: Engine, qid: str, p: float = 0.62, sha: str = "a" * 64) -> None:
    add_question(engine, qid)
    with engine.begin() as c:
        c.execute(
            text(
                "INSERT INTO forecasts (question_id, p, rationale, model, prompt_version, "
                "as_of, locked_at, sha256) VALUES (:q, :p, 'r', 'qwen3:8b', 'v1', :a, :l, :s)"
            ),
            {"q": qid, "p": p, "a": T0, "l": T1, "s": sha},
        )


def test_migrations_run_down_and_up_cleanly(engine: Engine) -> None:
    cfg = alembic_cfg(TEST_URL)
    command.downgrade(cfg, "base")
    with engine.connect() as c:
        assert c.execute(text("SELECT to_regclass('forecasts')")).scalar() is None
    command.upgrade(cfg, "head")
    with engine.connect() as c:
        assert c.execute(text("SELECT to_regclass('forecasts')")).scalar() == "forecasts"


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE forecasts SET p = 0.99",
        "DELETE FROM forecasts",
        "TRUNCATE forecasts CASCADE",
    ],
)
def test_forecasts_are_append_only(engine: Engine, sql: str) -> None:
    add_forecast(engine, "q-append", sha=hashlib.sha256(sql.encode()).hexdigest())
    with pytest.raises(DBAPIError, match="append-only"), engine.begin() as c:
        c.execute(text(sql))
    with engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM forecasts")).scalar() >= 1


@pytest.mark.parametrize("p", [0.0, 0.005, 0.995, 1.0])
def test_probability_must_be_clamped(engine: Engine, p: float) -> None:
    with pytest.raises(DBAPIError, match="p_clamped"):
        add_forecast(engine, "q-clamp", p=p, sha="b" * 64)


def lock(engine: Engine, qid: str, p: float = 0.62, **kw: Any) -> LockedForecast:
    add_question(engine, qid)
    with engine.begin() as c:
        return lock_forecast(
            c,
            question_id=qid,
            p=p,
            rationale="base rate 60%, news +2pp",
            model="qwen3:8b",
            prompt_version="v1",
            as_of=T0,
            **kw,
        )


def verify_id(engine: Engine, forecast_id: int) -> bool:
    with engine.connect() as c:
        return verify_forecast(c, forecast_id)


def test_locked_forecast_verifies_and_hash_survives_the_round_trip(engine: Engine) -> None:
    f = lock(engine, "q-lock", locked_at=T1)
    with engine.connect() as c:
        stored = c.execute(text("SELECT sha256 FROM forecasts WHERE id = :i"), {"i": f.id}).scalar()
    assert stored == f.sha256
    assert verify_id(engine, f.id)
    assert verify_id(engine, f.id)  # same record, same hash, every run


@pytest.mark.parametrize(
    "tamper",
    [
        "p = 0.63",
        "rationale = 'base rate 60%, news +3pp'",  # one byte changed
        "locked_at = locked_at + interval '1 microsecond'",
        "model = 'qwen3.5:4b'",
    ],
)
def test_changing_one_stored_field_makes_verify_fail(engine: Engine, tamper: str) -> None:
    f = lock(engine, "q-tamper", locked_at=datetime.now(UTC))
    # Simulates someone with owner access bypassing the append-only trigger.
    with engine.begin() as c:
        c.execute(text("ALTER TABLE forecasts DISABLE TRIGGER forecasts_no_update_delete"))
        c.execute(text(f"UPDATE forecasts SET {tamper} WHERE id = :i"), {"i": f.id})  # noqa: S608
        c.execute(text("ALTER TABLE forecasts ENABLE TRIGGER forecasts_no_update_delete"))
    assert not verify_id(engine, f.id)


@pytest.mark.parametrize(("p", "stored"), [(1.0, 0.99), (0.0, 0.01), (0.5, 0.5)])
def test_lock_clamps_probability(engine: Engine, p: float, stored: float) -> None:
    f = lock(engine, "q-clamp-lock", p=p, locked_at=datetime.now(UTC))
    with engine.connect() as c:
        got = c.execute(text("SELECT p FROM forecasts WHERE id = :i"), {"i": f.id}).scalar()
    assert got == stored
    assert verify_id(engine, f.id)


@pytest.mark.parametrize("p", [float("nan"), float("inf")])
def test_lock_rejects_non_finite_probability(engine: Engine, p: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        lock(engine, "q-nan", p=p)


def test_lock_rejects_naive_datetime(engine: Engine) -> None:
    with pytest.raises(ValueError, match="timezone"):
        lock(engine, "q-naive", locked_at=datetime(2026, 11, 20, 0, 5))


def test_verify_unknown_forecast_raises(engine: Engine) -> None:
    with pytest.raises(LookupError, match="999999"):
        verify_id(engine, 999999)


async def get_verify(engine: Engine, forecast_id: int) -> httpx.Response:
    transport = httpx.ASGITransport(app=create_app(engine))
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get(f"/forecasts/{forecast_id}/verify")


async def test_verify_endpoint_reports_match_then_mismatch(engine: Engine) -> None:
    f = lock(engine, "q-api", locked_at=datetime.now(UTC))
    r = await get_verify(engine, f.id)
    assert r.status_code == 200
    assert r.json() == {"id": f.id, "verified": True}
    with engine.begin() as c:
        c.execute(text("ALTER TABLE forecasts DISABLE TRIGGER forecasts_no_update_delete"))
        c.execute(text("UPDATE forecasts SET p = 0.63 WHERE id = :i"), {"i": f.id})
        c.execute(text("ALTER TABLE forecasts ENABLE TRIGGER forecasts_no_update_delete"))
    r = await get_verify(engine, f.id)
    assert r.status_code == 200
    assert r.json() == {"id": f.id, "verified": False}


async def test_verify_endpoint_unknown_forecast_is_404(engine: Engine) -> None:
    r = await get_verify(engine, 999999)
    assert r.status_code == 404


def test_document_cannot_be_published_after_it_was_fetched(engine: Engine) -> None:
    with pytest.raises(DBAPIError, match="published_not_after_fetch"), engine.begin() as c:
        c.execute(
            text(
                "INSERT INTO documents (url, source, published_at, fetched_at, sha256, text) "
                "VALUES ('https://x.test/a', 'test', :pub, :fetch, :s, 'body')"
            ),
            {"pub": T1, "fetch": T0, "s": "c" * 64},
        )
