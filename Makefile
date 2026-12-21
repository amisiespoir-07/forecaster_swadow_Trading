ifeq ($(OS),Windows_NT)
PY := .venv/Scripts/python
else
PY := .venv/bin/python
endif

# Windows App Control blocks SQLAlchemy's and mypy's compiled extensions, so build both as pure Python.
export DISABLE_SQLALCHEMY_CEXT := 1

.PHONY: install check lint typecheck test audit up down migrate

install:  ## create .venv and install the project with dev tools
	python -m venv .venv
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install --no-binary sqlalchemy,mypy -e ".[dev]"
	$(PY) -m pre_commit install

check: lint typecheck test  ## everything CI runs (except audit and secret scan)

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

typecheck:
	$(PY) -m mypy

test:
	$(PY) -m pytest

audit:
	$(PY) -m pip_audit --skip-editable

up:  ## start Postgres + pgvector (needs Docker; used from Phase 2)
	docker compose up -d

down:
	docker compose down

migrate:  ## apply database migrations
	$(PY) -m alembic upgrade head
