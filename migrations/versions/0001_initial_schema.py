"""T2.1 initial schema: questions, documents, evidence, append-only forecasts, scoring, metering.

Revision ID: 0001
Revises:
Plain SQL on purpose: the reviewer sees exactly what the database enforces.
"""

from alembic import op

revision = "0001"
down_revision = None

UPGRADE = [
    """
    CREATE TABLE questions (
        id               text PRIMARY KEY,
        text             text NOT NULL,
        resolution_rule  text NOT NULL,
        close_at         timestamptz NOT NULL,
        created_at       timestamptz NOT NULL DEFAULT now()
    )""",
    """
    CREATE TABLE documents (
        id            bigserial PRIMARY KEY,
        url           text NOT NULL UNIQUE,
        source        text NOT NULL,
        published_at  timestamptz NOT NULL,  -- from the source, never the fetch time
        fetched_at    timestamptz NOT NULL,
        sha256        char(64) NOT NULL UNIQUE,
        text          text NOT NULL,
        CONSTRAINT published_not_after_fetch CHECK (published_at <= fetched_at)
    )""",
    "CREATE INDEX documents_published_at ON documents (published_at)",
    """
    CREATE TABLE evidence_snapshots (
        id            bigserial PRIMARY KEY,
        question_id   text NOT NULL REFERENCES questions(id),
        as_of         timestamptz NOT NULL,
        document_ids  bigint[] NOT NULL,
        created_at    timestamptz NOT NULL DEFAULT now()
    )""",
    """
    CREATE TABLE traces (
        id           bigserial PRIMARY KEY,
        question_id  text NOT NULL REFERENCES questions(id),
        steps        jsonb NOT NULL,  -- every message and tool call, in order
        created_at   timestamptz NOT NULL DEFAULT now()
    )""",
    """
    CREATE TABLE forecasts (
        id                    bigserial PRIMARY KEY,
        question_id           text NOT NULL REFERENCES questions(id),
        p                     double precision NOT NULL,
        rationale             text NOT NULL,
        model                 text NOT NULL,
        prompt_version        text NOT NULL,
        as_of                 timestamptz NOT NULL,
        locked_at             timestamptz NOT NULL,
        sha256                char(64) NOT NULL UNIQUE,
        evidence_snapshot_id  bigint REFERENCES evidence_snapshots(id),
        trace_id              bigint REFERENCES traces(id),
        CONSTRAINT p_clamped CHECK (p BETWEEN 0.01 AND 0.99),
        CONSTRAINT evidence_before_lock CHECK (as_of <= locked_at)
    )""",
    # Product rule 2: forecasts are append-only. Enforced by the database, not by politeness.
    """
    CREATE FUNCTION forecasts_append_only() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
        RAISE EXCEPTION 'forecasts is append-only: % is not allowed; insert a new row instead',
            TG_OP USING ERRCODE = 'insufficient_privilege';
    END $$""",
    """
    CREATE TRIGGER forecasts_no_update_delete BEFORE UPDATE OR DELETE ON forecasts
        FOR EACH ROW EXECUTE FUNCTION forecasts_append_only()""",
    """
    CREATE TRIGGER forecasts_no_truncate BEFORE TRUNCATE ON forecasts
        FOR EACH STATEMENT EXECUTE FUNCTION forecasts_append_only()""",
    """
    CREATE TABLE resolutions (
        question_id  text PRIMARY KEY REFERENCES questions(id),
        outcome      smallint NOT NULL CHECK (outcome IN (0, 1)),
        resolved_at  timestamptz NOT NULL,
        source       text NOT NULL,
        notes        text
    )""",
    """
    CREATE TABLE scores (
        id           bigserial PRIMARY KEY,
        forecast_id  bigint NOT NULL UNIQUE REFERENCES forecasts(id),
        brier        double precision NOT NULL,
        log_loss     double precision NOT NULL,
        scored_at    timestamptz NOT NULL DEFAULT now()
    )""",
    """
    CREATE TABLE llm_calls (
        id             bigserial PRIMARY KEY,
        trace_id       bigint REFERENCES traces(id),
        model          text NOT NULL,
        input_tokens   integer NOT NULL,
        output_tokens  integer NOT NULL,
        cost_usd       numeric(12, 6) NOT NULL DEFAULT 0,  -- 0 for local models, still metered
        latency_ms     integer NOT NULL,
        cache_hit      boolean NOT NULL,
        created_at     timestamptz NOT NULL DEFAULT now()
    )""",
]

DOWNGRADE = [
    "DROP TABLE llm_calls",
    "DROP TABLE scores",
    "DROP TABLE resolutions",
    "DROP TABLE forecasts",  # dropping the table drops its triggers
    "DROP FUNCTION forecasts_append_only()",
    "DROP TABLE traces",
    "DROP TABLE evidence_snapshots",
    "DROP TABLE documents",
    "DROP TABLE questions",
]


def upgrade() -> None:
    for sql in UPGRADE:
        op.execute(sql)


def downgrade() -> None:
    for sql in DOWNGRADE:
        op.execute(sql)
