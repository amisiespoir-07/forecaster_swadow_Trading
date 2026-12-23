"""T3.2 market-price feed: Manifold's public API (free, no key, reachable from Singapore).

Each yes/no market becomes a document holding its price at lastUpdatedTime. That time comes
from Manifold, so the agent only sees a price once it existed. Every new price is a new
snapshot (the URL carries the time), so old prices are kept, never overwritten.
"""

from datetime import UTC, datetime
from typing import Any

from forecaster.ingest.news import Article, Source

MANIFOLD_URL = "https://api.manifold.markets/v0/search-markets"


def parse_manifold(payload: list[dict[str, Any]]) -> list[Article]:
    out = []
    for m in payload:
        ms, p = m.get("lastUpdatedTime"), m.get("probability")
        if m.get("outcomeType") != "BINARY" or not isinstance(p, int | float):
            continue  # only yes/no markets have a single price to forecast against
        if not isinstance(ms, int):
            continue  # no trustworthy date: rejected, never guessed
        at = datetime.fromtimestamp(ms / 1000, UTC)
        status = f"resolved {m.get('resolution')}" if m.get("isResolved") else "open"
        text = (
            f"Manifold market: {m['question']}\n"
            f"Probability YES: {p:.1%}\n"
            f"As of: {at:%Y-%m-%dT%H:%M:%SZ}\n"
            f"Status: {status}"
        )
        out.append(Article(f"{m['url']}#t={ms}", m["question"], text, at, "manifold"))
    return out


MANIFOLD = Source(
    "Manifold",
    MANIFOLD_URL,
    lambda q: {"term": q, "limit": "50"},
    parse_manifold,
)
