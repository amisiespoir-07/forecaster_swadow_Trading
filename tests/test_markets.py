"""T3.2 market-price feed (Manifold public API, no key). Local stubs only: no live network (A7)."""

import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from sqlalchemy import Engine

from forecaster.ingest.markets import MANIFOLD, parse_manifold
from forecaster.ingest.news import NewsClient, store_documents

UPDATED_MS = 1_766_232_000_000  # 2025-12-20T12:00:00Z
NOW = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)


def market(**over: Any) -> dict[str, Any]:
    m = {
        "id": "abc123",
        "question": "Will the Fed cut rates in January 2027?",
        "url": "https://manifold.markets/someone/will-the-fed-cut",
        "outcomeType": "BINARY",
        "probability": 0.634,
        "lastUpdatedTime": UPDATED_MS,
        "isResolved": False,
    }
    return {**m, **over}


def test_parse_open_binary_market() -> None:
    [a] = parse_manifold([market()])
    assert a.source == "manifold"
    assert a.title == "Will the Fed cut rates in January 2027?"
    assert a.published_at == datetime(2025, 12, 20, 12, 0, tzinfo=UTC)  # from the source
    assert a.url == f"https://manifold.markets/someone/will-the-fed-cut#t={UPDATED_MS}"
    assert "Probability YES: 63.4%" in a.text
    assert "2025-12-20T12:00:00Z" in a.text
    assert "open" in a.text


def test_parse_resolved_market_says_how_it_resolved() -> None:
    [a] = parse_manifold([market(isResolved=True, resolution="NO", probability=0.02)])
    assert "resolved NO" in a.text


@pytest.mark.parametrize(
    "bad",
    [
        {"lastUpdatedTime": None},  # no trustworthy date: rejected, never guessed
        {"lastUpdatedTime": "yesterday"},
        {"outcomeType": "MULTIPLE_CHOICE", "probability": None},  # not a yes/no market
        {"probability": None},
    ],
)
def test_parse_rejects_undated_or_non_binary_markets(bad: dict[str, Any]) -> None:
    assert parse_manifold([market(**bad)]) == []


def test_new_price_is_a_new_snapshot_not_a_duplicate() -> None:
    old, new = parse_manifold([market(), market(probability=0.7, lastUpdatedTime=UPDATED_MS + 1)])
    assert old.url != new.url
    assert old.text != new.text


async def test_client_calls_manifold_search_through_the_shared_quota() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=[market()])

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    feed = NewsClient(http, daily_quota=5, clock=lambda: NOW, source=MANIFOLD)
    [a] = await feed.search("fed rates")
    await feed.search("fed rates")  # cached
    assert a.source == "manifold"
    assert len(seen) == 1
    assert seen[0].url.host == "api.manifold.markets"
    assert seen[0].url.params["term"] == "fed rates"
    assert feed.calls_today() == 1


def test_an_undated_market_never_reaches_documents(db: Engine) -> None:
    tag = uuid.uuid4().hex
    undated = market(url=f"https://manifold.markets/x/{tag}", lastUpdatedTime=None)
    with db.begin() as c:
        assert store_documents(c, parse_manifold([undated]), fetched_at=NOW) == 0
        dated = market(url=f"https://manifold.markets/x/{tag}", question=f"Q {tag}")
        assert store_documents(c, parse_manifold([dated]), fetched_at=NOW) == 1
