"""T3.3 point-in-time search (protected, A4): the agent can never see the future.

Every query path filters `published_at <= :as_of` inside SQL, so no later code can forget
it. Hybrid search fuses the two already-filtered lists, so it inherits the filter.
as_of must carry a timezone: a naive time would be read in the server's zone and could leak.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import Connection, text

DIM = 768  # nomic-embed-text
RRF_K = 60  # standard reciprocal-rank-fusion constant


@dataclass(frozen=True)
class Hit:
    document_id: int
    source: str
    title: str
    published_at: datetime
    snippet: str
    score: float


@dataclass(frozen=True)
class Document:
    id: int
    source: str
    title: str
    published_at: datetime
    text: str


def read_document(conn: Connection, document_id: int, as_of: datetime) -> Document | None:
    """The agent's read tool: a document by id, but only if it existed at as_of."""
    _check(as_of)
    row = conn.execute(
        text(
            "SELECT id, source, title, published_at, text FROM documents "
            "WHERE id = :i AND published_at <= :as_of"
        ),
        {"i": document_id, "as_of": as_of},
    ).one_or_none()
    return Document(row.id, row.source, row.title, row.published_at, row.text) if row else None


def _check(as_of: datetime, embedding: list[float] | None = None) -> None:
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("as_of must have a timezone; a naive time could leak future documents")
    if embedding is not None and len(embedding) != DIM:
        raise ValueError(f"embedding must have {DIM} dimensions, got {len(embedding)}")


def _vec(embedding: list[float]) -> str:
    return "[" + ",".join(repr(float(x)) for x in embedding) + "]"


def _hits(rows: Any) -> list[Hit]:
    return [Hit(r.id, r.source, r.title, r.published_at, r.snippet, float(r.score)) for r in rows]


def keyword_search(conn: Connection, query: str, as_of: datetime, k: int = 10) -> list[Hit]:
    _check(as_of)
    rows = conn.execute(
        text(
            "SELECT d.id, d.source, d.title, d.published_at, ts_rank(d.tsv, q) AS score, "
            "ts_headline('english', d.text, q, "
            "'StartSel=**, StopSel=**, MaxFragments=2, MaxWords=30, MinWords=10') "
            "AS snippet "
            "FROM documents d, websearch_to_tsquery('english', :q) q "
            "WHERE d.tsv @@ q AND d.published_at <= :as_of "
            "ORDER BY score DESC, d.id LIMIT :k"
        ),
        {"q": query, "as_of": as_of, "k": k},
    )
    return _hits(rows)


def vector_search(
    conn: Connection, embedding: list[float], as_of: datetime, k: int = 10
) -> list[Hit]:
    _check(as_of, embedding)
    rows = conn.execute(
        text(
            "SELECT id, source, title, published_at, left(text, 300) AS snippet, "
            "1 - (embedding <=> CAST(:e AS vector)) AS score "
            "FROM documents WHERE embedding IS NOT NULL AND published_at <= :as_of "
            "ORDER BY embedding <=> CAST(:e AS vector), id LIMIT :k"
        ),
        {"e": _vec(embedding), "as_of": as_of, "k": k},
    )
    return _hits(rows)


def hybrid_search(
    conn: Connection, query: str, embedding: list[float], as_of: datetime, k: int = 10
) -> list[Hit]:
    """Reciprocal rank fusion of the keyword and vector lists, both filtered in SQL."""
    _check(as_of, embedding)
    pool = 4 * k
    best: dict[int, Hit] = {}
    score: dict[int, float] = {}
    for hits in (
        keyword_search(conn, query, as_of, pool),
        vector_search(conn, embedding, as_of, pool),
    ):
        for rank, h in enumerate(hits, start=1):
            best.setdefault(h.document_id, h)  # keyword hit first: its snippet is highlighted
            score[h.document_id] = score.get(h.document_id, 0.0) + 1 / (RRF_K + rank)
    order = sorted(score, key=lambda i: (-score[i], i))[:k]
    return [Hit(**{**best[i].__dict__, "score": score[i]}) for i in order]


def search(
    conn: Connection,
    query: str,
    as_of: datetime,
    embedding: list[float] | None = None,
    k: int = 10,
) -> list[Hit]:
    """The agent's search tool: hybrid when a query embedding is given, keyword otherwise."""
    if embedding is None:
        return keyword_search(conn, query, as_of, k)
    return hybrid_search(conn, query, embedding, as_of, k)


def store_embedding(conn: Connection, document_id: int, embedding: list[float]) -> None:
    if len(embedding) != DIM:
        raise ValueError(f"embedding must have {DIM} dimensions, got {len(embedding)}")
    conn.execute(
        text("UPDATE documents SET embedding = CAST(:e AS vector) WHERE id = :i"),
        {"e": _vec(embedding), "i": document_id},
    )
