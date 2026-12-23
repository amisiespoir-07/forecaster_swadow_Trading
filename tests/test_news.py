"""T3.1 first news source (GDELT DOC API). Every test uses a local stub: no live network (A7)."""

import uuid
from datetime import UTC, date, datetime, timedelta

import httpx
import pytest
from sqlalchemy import Engine, text

from forecaster.ingest.news import (
    Article,
    NewsClient,
    QuotaExceeded,
    parse_gdelt,
    store_documents,
)

NOW = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)


def gdelt_payload(*items: dict[str, str]) -> dict[str, object]:
    return {"articles": list(items)}


def item(url: str, title: str, seendate: str = "20261220T143000Z") -> dict[str, str]:
    return {"url": url, "title": title, "seendate": seendate, "domain": "example.test"}


def stub(payload: dict[str, object]) -> tuple[httpx.AsyncClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=payload)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), seen


def test_parse_takes_published_at_from_the_source_in_utc() -> None:
    [a] = parse_gdelt(gdelt_payload(item("https://n.test/a", "Fed holds rates")))
    assert a == Article(
        url="https://n.test/a",
        title="Fed holds rates",
        text="Fed holds rates",
        published_at=datetime(2026, 12, 20, 14, 30, tzinfo=UTC),
        source="gdelt",
    )


@pytest.mark.parametrize("bad", ["", "yesterday", "2026-12-20"])
def test_parse_rejects_articles_without_a_trustworthy_date(bad: str) -> None:
    assert parse_gdelt(gdelt_payload(item("https://n.test/b", "t", seendate=bad))) == []


def test_parse_handles_an_empty_response() -> None:
    assert parse_gdelt({}) == []


async def test_search_calls_the_stub_and_caches_by_query() -> None:
    http, seen = stub(gdelt_payload(item("https://n.test/a", "Fed holds rates")))
    news = NewsClient(http, daily_quota=10, clock=lambda: NOW)
    first = await news.search("federal reserve")
    again = await news.search("federal reserve")
    assert first == again
    assert len(first) == 1
    assert len(seen) == 1  # second call served from the cache
    assert seen[0].url.params["query"] == "federal reserve"


async def test_quota_blocks_calls_past_the_daily_limit_and_resets_next_day() -> None:
    http, seen = stub(gdelt_payload())
    today = NOW
    news = NewsClient(http, daily_quota=2, clock=lambda: today)
    await news.search("a")
    await news.search("b")
    with pytest.raises(QuotaExceeded, match="2"):
        await news.search("c")
    assert len(seen) == 2  # the blocked call never reached the network
    assert news.calls_today() == 2
    today = NOW + timedelta(days=1)
    await news.search("c")
    assert len(seen) == 3
    assert news.calls_on(date(2026, 12, 22)) == 1


async def test_http_errors_still_count_against_the_quota() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429)

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    news = NewsClient(http, daily_quota=1, clock=lambda: NOW)
    with pytest.raises(httpx.HTTPStatusError):
        await news.search("a")
    with pytest.raises(QuotaExceeded):
        await news.search("a")


def art(url: str, title: str, published_at: datetime = NOW - timedelta(hours=1)) -> Article:
    return Article(url=url, title=title, text=title, published_at=published_at, source="gdelt")


def test_store_dedupes_by_url_and_by_content_hash(db: Engine) -> None:
    tag = uuid.uuid4().hex
    a = art(f"https://n.test/{tag}/1", f"Story {tag}")
    same_url = art(a.url, f"Edited story {tag}")
    same_text = art(f"https://n.test/{tag}/2", a.text)  # syndicated copy, new URL
    other = art(f"https://n.test/{tag}/3", f"Other story {tag}")
    with db.begin() as c:
        assert store_documents(c, [a, same_url, same_text, other], fetched_at=NOW) == 2
        assert store_documents(c, [a, other], fetched_at=NOW) == 0
        rows = c.execute(
            text(
                "SELECT url, published_at, fetched_at FROM documents WHERE url LIKE :p ORDER BY url"
            ),
            {"p": f"https://n.test/{tag}/%"},
        ).all()
    assert [r.url for r in rows] == [a.url, other.url]
    assert rows[0].published_at == a.published_at  # from the source, not the fetch time
    assert rows[0].fetched_at == NOW


def test_store_skips_articles_dated_after_the_fetch(db: Engine) -> None:
    tag = uuid.uuid4().hex
    future = art(f"https://n.test/{tag}/f", f"From the future {tag}", NOW + timedelta(minutes=1))
    with db.begin() as c:
        assert store_documents(c, [future], fetched_at=NOW) == 0
