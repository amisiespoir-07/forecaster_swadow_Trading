"""Alembic environment. Protected path (rule A4): changes need a senior's review."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine

from forecaster.config import Settings

config = context.config
if config.config_file_name and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name)

# Tests pass a URL in; otherwise use FORECASTER_DATABASE_URL.
url = config.attributes.get("database_url") or Settings().database_url

with create_engine(url).connect() as connection:
    context.configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()
