"""T3.2 polite crawler. Every site is a local stub: no live network (A7)."""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime

import httpx
import pytest
from sqlalchemy import Engine

from forecaster.ingest.crawler import (
    SITES,
    USER_AGENT,
    Crawler,
    Site,
    extract_page,
    parse_feed,
)
from forecaster.ingest.news import store_documents

NOW = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)
SITE = Site("Example", "https://news.test/feed.xml", "news.test")

RSS = """<?xml version="1.0"?><rss version="2.0"><channel>
<item><title>Rates held</title><link>https://news.test/a</link>
<pubDate>Fri, 18 Dec 2026 15:00:00 +0100</pubDate></item>
<item><title>No date here</title><link>https://news.test/b</link></item>
<item><title>Bad date</title><link>https://news.test/c</link><pubDate>soon</pubDate></item>
</channel></rss>"""

ATOM = """<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">
<entry><title>Budget published</title><link href="https://news.test/d"/>
<published>2026-12-21T06:00:03+00:00</published><updated>2026-12-21T07:00:00+00:00</updated></entry>
</feed>"""


def page(body: str = "<p>First para.</p><p>Second para.</p>", head: str = "") -> str:
    return f"<html><head><title>Page title</title>{head}</head><body>{body}</body></html>"


def test_parse_rss_items_and_dates() -> None:
    a, b, c = parse_feed(RSS)
    assert (a.url, a.title) == ("https://news.test/a", "Rates held")
    assert a.published_at == datetime(2026, 12, 18, 14, 0, tzinfo=UTC)
    assert b.published_at is None
    assert c.published_at is None


def test_parse_atom_uses_published_not_updated() -> None:
    [d] = parse_feed(ATOM)
    assert d.url == "https://news.test/d"
    assert d.published_at == datetime(2026, 12, 21, 6, 0, 3, tzinfo=UTC)


@pytest.mark.parametrize(
    "head",
    [
        '<meta property="article:published_time" content="2026-12-18T09:30:00Z">',
        '<script type="application/ld+json">{"datePublished": "2026-12-18T09:30:00Z"}</script>',
        '<meta name="DC.date.issued" content="2026-12-18T10:30:00+01:00">',
    ],
)
def test_extract_finds_the_page_date(head: str) -> None:
    title, published, body = extract_page(page(head=head))
    assert title == "Page title"
    assert published == datetime(2026, 12, 18, 9, 30, tzinfo=UTC)
    assert body == "First para.\n\nSecond para."


def test_extract_reads_time_tags_and_skips_scripts() -> None:
    html = page(
        '<time datetime="2026-12-18T09:30:00Z">18 Dec</time>'
        "<script>var p = '<p>not text</p>';</script><p>Real text.</p>"
    )
    _, published, body = extract_page(html)
    assert published == datetime(2026, 12, 18, 9, 30, tzinfo=UTC)
    assert body == "Real text."


@pytest.mark.parametrize("value", ["2026-12-18", "2026-12-18T09:30:00", "yesterday"])
def test_extract_rejects_dates_without_a_timezone(value: str) -> None:
    _, published, _ = extract_page(
        page(head=f'<meta property="article:published_time" content="{value}">')
    )
    assert published is None


class Web:
    """A fake internet: url -> response, recording every request in order."""

    def __init__(self, routes: dict[str, httpx.Response | Callable[[], httpx.Response]]) -> None:
        self.routes = routes
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        r = self.routes.get(str(request.url), httpx.Response(404))
        return r() if callable(r) else r

    @property
    def urls(self) -> list[str]:
        return [str(r.url) for r in self.requests]


def crawler(web: Web, **kw: object) -> tuple[Crawler, list[float]]:
    slept: list[float] = []
    clock = [0.0]

    async def fake_sleep(s: float) -> None:
        slept.append(s)
        clock[0] += s

    c = Crawler(
        httpx.AsyncClient(transport=httpx.MockTransport(web)),
        clock=lambda: NOW,
        monotonic=lambda: clock[0],
        sleep=fake_sleep,
        **kw,  # type: ignore[arg-type]
    )
    return c, slept


ROBOTS_OK = httpx.Response(200, text="User-agent: *\nDisallow: /private/\n")


async def test_crawl_fetches_feed_then_pages_and_keeps_only_dated_ones() -> None:
    web = Web(
        {
            "https://news.test/robots.txt": ROBOTS_OK,
            "https://news.test/feed.xml": httpx.Response(200, text=RSS),
            "https://news.test/a": httpx.Response(200, text=page()),
            "https://news.test/b": httpx.Response(200, text=page()),  # undated everywhere
            "https://news.test/c": httpx.Response(200, text=page()),
        }
    )
    c, _ = crawler(web)
    [a] = await c.crawl(SITE)
    assert (a.url, a.title, a.source) == ("https://news.test/a", "Rates held", "Example")
    assert a.text == "First para.\n\nSecond para."
    assert a.published_at == datetime(2026, 12, 18, 14, 0, tzinfo=UTC)
    assert all(r.headers["user-agent"] == USER_AGENT for r in web.requests)


async def test_the_later_of_feed_and_page_date_wins() -> None:
    later = page(head='<meta property="article:published_time" content="2026-12-19T08:00:00Z">')
    web = Web(
        {
            "https://news.test/robots.txt": ROBOTS_OK,
            "https://news.test/feed.xml": httpx.Response(200, text=RSS),
            "https://news.test/a": httpx.Response(200, text=later),
        }
    )
    c, _ = crawler(web)
    [a] = await c.crawl(SITE)
    assert a.published_at == datetime(2026, 12, 19, 8, 0, tzinfo=UTC)  # never earlier than either


async def test_robots_disallow_and_off_site_links_are_never_fetched() -> None:
    feed = """<rss><channel>
    <item><title>Secret</title><link>https://news.test/private/x</link>
    <pubDate>Fri, 18 Dec 2026 15:00:00 +0000</pubDate></item>
    <item><title>Elsewhere</title><link>https://evil.test/y</link>
    <pubDate>Fri, 18 Dec 2026 15:00:00 +0000</pubDate></item>
    </channel></rss>"""
    web = Web(
        {
            "https://news.test/robots.txt": ROBOTS_OK,
            "https://news.test/feed.xml": httpx.Response(200, text=feed),
        }
    )
    c, _ = crawler(web)
    assert await c.crawl(SITE) == []
    assert web.urls == ["https://news.test/robots.txt", "https://news.test/feed.xml"]


async def test_robots_404_allows_but_robots_error_blocks_everything() -> None:
    feed_only = {"https://news.test/feed.xml": httpx.Response(200, text=ATOM)}
    web = Web({**feed_only, "https://news.test/d": httpx.Response(200, text=page())})
    c, _ = crawler(web)
    assert len(await c.crawl(SITE)) == 1  # no robots.txt (404) means allowed

    web = Web({**feed_only, "https://news.test/robots.txt": httpx.Response(503)})
    c, _ = crawler(web)
    assert await c.crawl(SITE) == []
    assert web.urls == ["https://news.test/robots.txt"]  # unsure, so nothing else fetched


async def test_requests_to_one_host_are_spaced_by_crawl_delay() -> None:
    web = Web(
        {
            "https://news.test/robots.txt": httpx.Response(
                200, text="User-agent: *\nCrawl-delay: 10\n"
            ),
            "https://news.test/feed.xml": httpx.Response(200, text=ATOM),
            "https://news.test/d": httpx.Response(200, text=page()),
        }
    )
    c, slept = crawler(web, min_interval_s=5.0)
    await c.crawl(SITE)
    assert len(web.requests) == 3
    assert slept == [10.0, 10.0]  # robots asks for more than our 5 s minimum


async def test_daily_cap_per_host_stops_the_crawl() -> None:
    web = Web(
        {
            "https://news.test/robots.txt": ROBOTS_OK,
            "https://news.test/feed.xml": httpx.Response(200, text=RSS),
            "https://news.test/a": httpx.Response(200, text=page()),
        }
    )
    c, _ = crawler(web, daily_cap_per_host=2)
    assert await c.crawl(SITE) == []  # robots + feed used the cap; no page fetched
    assert len(web.requests) == 2

    web.requests.clear()
    c, _ = crawler(web, daily_cap_per_host=3)
    [a] = await c.crawl(SITE)  # cap hit after page a: what was fetched is kept
    assert a.url == "https://news.test/a"
    assert len(web.requests) == 3


async def test_a_failing_page_is_skipped_not_fatal() -> None:
    web = Web(
        {
            "https://news.test/robots.txt": ROBOTS_OK,
            "https://news.test/feed.xml": httpx.Response(200, text=RSS),
            "https://news.test/a": httpx.Response(500),
        }
    )
    c, _ = crawler(web)
    assert await c.crawl(SITE) == []


async def test_feed_only_site_uses_the_feed_summary_and_fetches_no_pages() -> None:
    feed = """<rss><channel><item><title>Proposed rule</title>
    <link>https://news.test/rule</link><description>We propose to revise ...</description>
    <pubDate>Mon, 21 Dec 2026 05:00:00 +0000</pubDate></item></channel></rss>"""
    web = Web(
        {
            "https://news.test/robots.txt": ROBOTS_OK,
            "https://news.test/feed.xml": httpx.Response(200, text=feed),
        }
    )
    c, _ = crawler(web)
    [a] = await c.crawl(
        Site("Example", "https://news.test/feed.xml", "news.test", fetch_pages=False)
    )
    assert (a.title, a.text) == ("Proposed rule", "We propose to revise ...")
    assert web.urls == ["https://news.test/robots.txt", "https://news.test/feed.xml"]


def test_broken_json_ld_is_ignored() -> None:
    head = '<script type="application/ld+json">{not json</script>'
    assert extract_page(page(head=head))[1] is None


def boom() -> httpx.Response:
    raise httpx.ConnectError("down")


async def test_unreachable_robots_means_nothing_is_fetched() -> None:
    web = Web({"https://news.test/robots.txt": boom})
    c, _ = crawler(web)
    assert await c.crawl(SITE) == []
    assert web.urls == ["https://news.test/robots.txt"]


async def test_missing_feed_and_unreachable_pages_are_skipped() -> None:
    web = Web({"https://news.test/robots.txt": ROBOTS_OK})
    c, _ = crawler(web)
    assert await c.crawl(SITE) == []  # feed 404

    web = Web(
        {
            "https://news.test/robots.txt": ROBOTS_OK,
            "https://news.test/feed.xml": httpx.Response(200, text=ATOM),
            "https://news.test/d": boom,
        }
    )
    c, _ = crawler(web)
    assert await c.crawl(SITE) == []


def test_the_five_sites_are_configured_on_their_own_hosts() -> None:
    assert [s.name for s in SITES] == [
        "Federal Register",
        "GOV.UK",
        "ECB",
        "Bank of England",
        "Ethereum Foundation blog",
    ]
    for s in SITES:
        assert httpx.URL(s.feed_url).host == s.host


async def test_an_undated_crawled_page_never_reaches_documents(db: Engine) -> None:
    tag = uuid.uuid4().hex
    feed = f"""<rss><channel><item><title>Undated {tag}</title>
    <link>https://news.test/{tag}</link></item></channel></rss>"""
    web = Web(
        {
            "https://news.test/feed.xml": httpx.Response(200, text=feed),
            f"https://news.test/{tag}": httpx.Response(200, text=page()),
        }
    )
    c, _ = crawler(web)
    articles = await c.crawl(SITE)
    with db.begin() as conn:
        assert store_documents(conn, articles, fetched_at=NOW) == 0
