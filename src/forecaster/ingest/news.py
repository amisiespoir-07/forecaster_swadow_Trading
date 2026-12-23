"""T3.1 first news source: the GDELT DOC 2.0 API (free, no key, no sign-up).

published_at is GDELT's "seendate": when GDELT first saw the article. It comes from the
source, never from our fetch time, and it is never earlier than the real publish time,
so filtering on it can't leak the future. Articles without a parseable date are dropped.
"""

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import httpx
from sqlalchemy import Connection, text

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"


@dataclass(frozen=True)
class Article:
    url: str
    title: str
    text: str
    published_at: datetime
    source: str


class QuotaExceeded(RuntimeError):
    pass


def parse_gdelt(payload: dict[str, Any]) -> list[Article]:
    out = []
    for a in payload.get("articles", []):
        try:
            published = datetime.strptime(a["seendate"], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        except (KeyError, ValueError):
            continue  # no trustworthy date: rejected, never guessed
        # shortcut: GDELT gives no body, so text is the title; T3.2's extractor adds bodies.
        out.append(Article(a["url"], a["title"], a["title"], published, "gdelt"))
    return out


@dataclass(frozen=True)
class Source:
    name: str
    url: str
    params: Callable[[str], dict[str, str]]
    parse: Callable[[Any], list[Article]]


GDELT = Source(
    "GDELT",
    GDELT_URL,
    lambda q: {"query": q, "mode": "artlist", "format": "json", "maxrecords": "75"},
    parse_gdelt,
)


class NewsClient:
    # shortcut: cache and quota live in memory, so a restart resets them;
    # move them to Postgres (needs a migration) before ingestion runs on a schedule.
    def __init__(
        self,
        http: httpx.AsyncClient,
        daily_quota: int,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        source: Source = GDELT,
    ) -> None:
        self._source = source
        self._http = http
        self._quota = daily_quota
        self._clock = clock
        self._cache: dict[str, list[Article]] = {}
        self._calls: dict[date, int] = {}

    def calls_on(self, day: date) -> int:
        return self._calls.get(day, 0)

    def calls_today(self) -> int:
        return self.calls_on(self._clock().date())

    async def search(self, query: str) -> list[Article]:
        if query in self._cache:
            return self._cache[query]
        today = self._clock().date()
        if self.calls_on(today) >= self._quota:
            raise QuotaExceeded(
                f"daily {self._source.name} quota of {self._quota} calls used up for {today}"
            )
        self._calls[today] = self.calls_on(today) + 1  # counted before sending: failures count too
        r = await self._http.get(self._source.url, params=self._source.params(query))
        r.raise_for_status()
        self._cache[query] = articles = self._source.parse(r.json())
        return articles


def store_documents(conn: Connection, articles: Iterable[Article], fetched_at: datetime) -> int:
    """Insert new articles; duplicates by URL or content hash are skipped. Returns rows added."""
    added = 0
    for a in articles:
        if a.published_at > fetched_at:
            continue  # the schema forbids it; skip one bad row instead of failing the batch
        added += conn.execute(
            text(
                "INSERT INTO documents "
                "(url, source, published_at, fetched_at, sha256, title, text) "
                "VALUES (:url, :source, :pub, :fetched, :sha, :title, :text) "
                "ON CONFLICT DO NOTHING"
            ),
            {
                "url": a.url,
                "source": a.source,
                "pub": a.published_at,
                "fetched": fetched_at,
                "sha": hashlib.sha256(a.text.encode("utf-8")).hexdigest(),
                "title": a.title,
                "text": a.text,
            },
        ).rowcount
    return added
