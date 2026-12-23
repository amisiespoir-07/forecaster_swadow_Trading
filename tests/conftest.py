"""Shared real-Postgres fixture. Skips locally if Postgres is down; fails in CI."""

import os
from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import InterfaceError, OperationalError

from forecaster.config import Settings


@pytest.fixture(scope="session")
def db() -> Iterator[Engine]:
    url = os.environ.get("FORECASTER_TEST_DATABASE_URL") or (
        make_url(Settings(_env_file=None).database_url)  # type: ignore[call-arg]
        .set(database="forecaster_test")
        .render_as_string(hide_password=False)
    )
    admin = create_engine(make_url(url).set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as c:
            name = make_url(url).database
            q = text("SELECT 1 FROM pg_database WHERE datname = :d")
            if not c.execute(q, {"d": name}).scalar():
                c.execute(text(f'CREATE DATABASE "{name}"'))
    except (OperationalError, InterfaceError) as e:
        if os.environ.get("CI"):
            pytest.fail(f"CI needs Postgres, but it is unreachable: {e}")
        pytest.skip("Postgres not running locally: start it with `make up`")
    finally:
        admin.dispose()
    cfg = Config("alembic.ini")
    cfg.attributes["database_url"] = url
    cfg.attributes["configure_logger"] = False
    command.upgrade(cfg, "head")  # never downgrade here: that is test_schema's job
    eng = create_engine(url)
    yield eng
    eng.dispose()
