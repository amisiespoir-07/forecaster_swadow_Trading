"""T3.2 polite crawler for a fixed allow-list of sites.

Feed first (RSS or Atom gives each item's URL and date), then the page itself for the body.
Rules: only allow-listed hosts; obey robots.txt (an error fetching it means "fetch nothing");
space requests to a host by max(our minimum, its Crawl-delay); cap requests per host per day.
Dates must carry a timezone; when the feed and the page both give one, the later wins, so a
document is never visible before it really existed. Undated items are rejected, never guessed.
Scraped text is untrusted data: it is stored, never treated as instructions.
"""

import asyncio
import json
import time
import xml.etree.ElementTree as ET
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from urllib.robotparser import RobotFileParser

import httpx

from forecaster.ingest.news import Article

USER_AGENT = "forecaster-research-bot/0.1"
DENY_ALL = ["User-agent: *", "Disallow: /"]


@dataclass(frozen=True)
class Site:
    name: str
    feed_url: str
    host: str
    fetch_pages: bool = True  # False: the feed's summary is the body; pages are never fetched


SITES = [
    # Its HTML pages send bots to a "prove you're human" page, which we respect; the feed
    # (meant for programs) carries each document's abstract.
    Site(
        "Federal Register",
        "https://www.federalregister.gov/api/v1/documents.rss?order=newest",
        "www.federalregister.gov",
        fetch_pages=False,
    ),
    Site("GOV.UK", "https://www.gov.uk/search/news-and-communications.atom", "www.gov.uk"),
    Site("ECB", "https://www.ecb.europa.eu/rss/press.html", "www.ecb.europa.eu"),
    Site("Bank of England", "https://www.bankofengland.co.uk/rss/news", "www.bankofengland.co.uk"),
    Site("Ethereum Foundation blog", "https://blog.ethereum.org/en/feed.xml", "blog.ethereum.org"),
]


@dataclass(frozen=True)
class FeedItem:
    url: str
    title: str
    published_at: datetime | None
    summary: str = ""


def _aware(dt: datetime | None) -> datetime | None:
    if dt is None or dt.tzinfo is None or dt.utcoffset() is None:
        return None  # no timezone: we can't tell when it really happened
    return dt.astimezone(UTC)


def _iso(value: str) -> datetime | None:
    try:
        return _aware(datetime.fromisoformat(value.strip()))
    except ValueError:
        return None


def _rfc822(value: str) -> datetime | None:
    try:
        return _aware(parsedate_to_datetime(value.strip()))
    except (TypeError, ValueError):
        return None


def parse_feed(xml: str) -> list[FeedItem]:
    """RSS 2.0 or Atom. Python 3.14's expat resists entity-expansion attacks; no DTDs are loaded."""
    root = ET.fromstring(xml)  # noqa: S314 (see docstring)

    def tag(e: ET.Element) -> str:
        return e.tag.rsplit("}", 1)[-1]

    def child(e: ET.Element, name: str) -> ET.Element | None:
        return next((c for c in e if tag(c) == name), None)

    def text_of(e: ET.Element, name: str) -> str:
        c = child(e, name)
        return (c.text or "").strip() if c is not None else ""

    items = []
    for e in root.iter():
        if tag(e) == "item":  # RSS
            when_rss = _rfc822(text_of(e, "pubDate"))
            items.append(
                FeedItem(
                    text_of(e, "link"), text_of(e, "title"), when_rss, text_of(e, "description")
                )
            )
        elif tag(e) == "entry":  # Atom: published, else updated (which is never earlier)
            link = child(e, "link")
            href = link.get("href", "") if link is not None else ""
            when = text_of(e, "published") or text_of(e, "updated")
            items.append(
                FeedItem(
                    href, text_of(e, "title"), _iso(when) if when else None, text_of(e, "summary")
                )
            )
    return items


DATE_META = {
    "article:published_time",
    "og:published_time",
    "dc.date.issued",
    "dcterms.issued",
    "date",
}


class _Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.dates: list[str] = []
        self.paras: list[str] = []
        self._in: str | None = None  # "title", "p", "ldjson", "skip"
        self._buf: list[str] = []

    def handle_starttag(self, t: str, attrs: list[tuple[str, str | None]]) -> None:
        a = {k: v or "" for k, v in attrs}
        if t == "meta" and (a.get("property") or a.get("name", "")).lower() in DATE_META:
            self.dates.append(a.get("content", ""))
        elif t == "time" and a.get("datetime"):
            self.dates.append(a["datetime"])
        elif t == "script" and a.get("type") == "application/ld+json":
            self._in, self._buf = "ldjson", []
        elif t in ("script", "style"):
            self._in = "skip"
        elif t in ("title", "p") and self._in is None:
            self._in, self._buf = t, []

    def handle_endtag(self, t: str) -> None:
        text = "".join(self._buf).strip()
        if t == "title" and self._in == "title":
            self.title = text
        elif t == "p" and self._in == "p" and text:
            self.paras.append(" ".join(text.split()))
        elif t == "script" and self._in == "ldjson":
            self.dates.extend(_ld_dates(text))
        elif not (t in ("script", "style") and self._in == "skip"):
            return
        self._in = None

    def handle_data(self, data: str) -> None:
        if self._in in ("title", "p", "ldjson"):
            self._buf.append(data)


def _ld_dates(raw: str) -> list[str]:
    try:
        data = json.loads(raw)
    except ValueError:
        return []
    nodes = data if isinstance(data, list) else [data, *data.get("@graph", [])]
    return [n["datePublished"] for n in nodes if isinstance(n, dict) and "datePublished" in n]


def extract_page(html: str) -> tuple[str, datetime | None, str]:
    """(title, first timezone-aware publish date or None, body paragraphs)."""
    p = _Page()
    p.feed(html)
    published = next((d for d in map(_iso, p.dates) if d is not None), None)
    return p.title, published, "\n\n".join(p.paras)


class _CapReached(Exception):
    pass


class Crawler:
    # shortcut: robots, spacing and the daily cap live in memory; persist with the quotas (0002).
    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        min_interval_s: float = 5.0,
        daily_cap_per_host: int = 200,
        max_items: int = 20,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        monotonic: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._http = http
        self._min = min_interval_s
        self._cap = daily_cap_per_host
        self._max_items = max_items
        self._clock = clock
        self._mono = monotonic
        self._sleep = sleep
        self._robots: dict[str, RobotFileParser] = {}
        self._last: dict[str, float] = {}
        self._count: dict[tuple[str, date], int] = {}

    async def _get(self, url: str) -> httpx.Response:
        host = httpx.URL(url).host
        key = (host, self._clock().date())
        if self._count.get(key, 0) >= self._cap:
            raise _CapReached(host)
        self._count[key] = self._count.get(key, 0) + 1
        rp = self._robots.get(host)
        delay = float(rp.crawl_delay(USER_AGENT) or 0) if rp else 0.0
        if host in self._last:
            wait = max(self._min, delay) - (self._mono() - self._last[host])
            if wait > 0:
                await self._sleep(wait)
        self._last[host] = self._mono()
        return await self._http.get(url, headers={"User-Agent": USER_AGENT})

    async def _allowed(self, url: str, site: Site) -> bool:
        u = httpx.URL(url)
        if u.scheme != "https" or u.host != site.host:
            return False  # allow-list: never leave the site's own host
        if u.host not in self._robots:
            rp = RobotFileParser()
            try:
                r = await self._get(f"https://{u.host}/robots.txt")
                if r.status_code == 200:
                    rp.parse(r.text.splitlines())
                elif r.status_code in (404, 410):
                    rp.parse([])  # no robots.txt: everything allowed
                else:
                    rp.parse(DENY_ALL)
            except httpx.HTTPError:
                rp.parse(DENY_ALL)  # unsure means no
            self._robots[u.host] = rp
        return self._robots[u.host].can_fetch(USER_AGENT, url)

    async def crawl(self, site: Site) -> list[Article]:
        out: list[Article] = []
        try:
            if not await self._allowed(site.feed_url, site):
                return out
            r = await self._get(site.feed_url)
            if r.status_code != 200:
                return out
            for item in parse_feed(r.text)[: self._max_items]:
                if not item.url or not await self._allowed(item.url, site):
                    continue
                if not site.fetch_pages:
                    if item.published_at is not None:  # undated: rejected
                        text = item.summary or item.title
                        out.append(
                            Article(item.url, item.title, text, item.published_at, site.name)
                        )
                    continue
                try:
                    page = await self._get(item.url)
                except httpx.HTTPError:
                    continue
                if page.status_code != 200:
                    continue
                title, page_date, body = extract_page(page.text)
                dates = [d for d in (item.published_at, page_date) if d is not None]
                if not dates:
                    continue  # no trustworthy date anywhere: rejected
                out.append(
                    Article(
                        item.url,
                        item.title or title,
                        body or item.title or title,
                        max(dates),
                        site.name,
                    )
                )
        except _CapReached:
            pass  # keep what was fetched before the cap
        return out
