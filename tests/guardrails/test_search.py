"""T3.3 leakage guardrail (protected): search must never return a document published after as_of.

A document dated one second after as_of, with the same words and the same embedding as a
document that is allowed, must not appear through keyword, vector or hybrid search.
"""

import random
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import Engine, text

from forecaster.retrieval.asof import (
    DIM,
    Hit,
    hybrid_search,
    keyword_search,
    read_document,
    search,
    store_embedding,
    vector_search,
)

AS_OF = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
Docs = tuple[str, list[float], int, int]  # tag, embedding, past id, future id


def unit(rng: random.Random) -> list[float]:
    v = [rng.gauss(0, 1) for _ in range(DIM)]
    n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v]


def add_doc(engine: Engine, tag: str, published: datetime, emb: list[float]) -> int:
    with engine.begin() as c:
        doc_id: int = c.execute(
            text(
                "INSERT INTO documents "
                "(url, source, published_at, fetched_at, sha256, title, text) "
                "VALUES (:u, 'test', :p, :f, :s, :t, :x) RETURNING id"
            ),
            {
                "u": f"https://leak.test/{uuid.uuid4().hex}",
                "p": published,
                "f": published + timedelta(minutes=1),
                "s": uuid.uuid4().hex * 2,
                "t": f"ECB holds rates {tag}",
                "x": f"The ECB kept interest rates unchanged. Marker {tag} inflation outlook.",
            },
        ).scalar_one()
        store_embedding(c, doc_id, emb)
    return doc_id


@pytest.fixture
def docs(db: Engine) -> Docs:
    tag = "zq" + uuid.uuid4().hex[:12]  # a word no other document contains
    emb = unit(random.Random(tag))
    past = add_doc(db, tag, AS_OF - timedelta(hours=1), emb)
    future = add_doc(db, tag, AS_OF + timedelta(seconds=1), emb)
    return tag, emb, past, future


def ids(hits: list[Hit]) -> list[int]:
    return [h.document_id for h in hits]


def test_keyword_search_never_returns_the_future(db: Engine, docs: Docs) -> None:
    tag, _, past, future = docs
    with db.connect() as c:
        hits = keyword_search(c, tag, AS_OF)
    assert ids(hits) == [past]
    assert future not in ids(hits)
    assert tag in hits[0].snippet
    assert hits[0].title == f"ECB holds rates {tag}"


def test_vector_search_never_returns_the_future(db: Engine, docs: Docs) -> None:
    _, emb, past, future = docs
    with db.connect() as c:
        hits = vector_search(c, emb, AS_OF, k=50)
    assert past in ids(hits)
    assert future not in ids(hits)
    assert hits[0].document_id == past  # identical embedding ranks first


def test_hybrid_search_never_returns_the_future(db: Engine, docs: Docs) -> None:
    tag, emb, past, future = docs
    with db.connect() as c:
        hits = hybrid_search(c, tag, emb, AS_OF, k=50)
        default = search(c, tag, AS_OF, embedding=emb, k=50)
    assert ids(hits)[0] == past
    assert future not in ids(hits)
    assert ids(default) == ids(hits)


def test_the_future_document_appears_once_as_of_moves_past_it(db: Engine, docs: Docs) -> None:
    tag, emb, past, future = docs
    later = AS_OF + timedelta(seconds=1)  # published_at <= as_of: equal is allowed
    with db.connect() as c:
        assert sorted(ids(keyword_search(c, tag, later))) == sorted([past, future])
        assert future in ids(vector_search(c, emb, later, k=50))
        assert future in ids(search(c, tag, later, embedding=emb, k=50))


def test_read_document_refuses_a_future_document_even_by_id(db: Engine, docs: Docs) -> None:
    tag, _, past, future = docs
    with db.connect() as c:
        got = read_document(c, past, AS_OF)
        assert got is not None
        assert (got.id, got.title) == (past, f"ECB holds rates {tag}")
        assert "Marker" in got.text
        assert read_document(c, future, AS_OF) is None  # exists, but not yet at as_of
        assert read_document(c, -1, AS_OF) is None
        with pytest.raises(ValueError, match="timezone"):
            read_document(c, past, datetime(2026, 12, 20, 12, 0))


def test_search_without_an_embedding_is_keyword_only(db: Engine, docs: Docs) -> None:
    tag, _, past, _ = docs
    with db.connect() as c:
        assert ids(search(c, tag, AS_OF)) == [past]


@pytest.mark.parametrize("fn", ["keyword", "vector", "hybrid"])
def test_naive_as_of_is_refused(db: Engine, fn: str) -> None:
    naive = datetime(2026, 12, 20, 12, 0)
    emb = [0.0] * DIM
    with db.connect() as c, pytest.raises(ValueError, match="timezone"):
        if fn == "keyword":
            keyword_search(c, "x", naive)
        elif fn == "vector":
            vector_search(c, emb, naive)
        else:
            hybrid_search(c, "x", emb, naive)


def test_embedding_of_the_wrong_size_is_refused(db: Engine) -> None:
    with db.connect() as c, pytest.raises(ValueError, match="768"):
        vector_search(c, [0.1, 0.2], AS_OF)
    with db.connect() as c, pytest.raises(ValueError, match="768"):
        store_embedding(c, 1, [0.1, 0.2])
