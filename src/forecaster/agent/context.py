"""T4.3 context management: fit evidence into a token budget without losing any id.

Each document is fenced as <document id=...>...</document>. Its header (id, source, date,
title) is always kept so every cited id stays resolvable; only body text is cut, shortest
documents first kept whole, and every cut is logged. Untrusted text has "<" escaped, so a
scraped page can neither close its fence nor fake a new document.
"""

import logging

from forecaster.retrieval.asof import Document as Evidence

log = logging.getLogger(__name__)

CHARS_PER_TOKEN = 4  # shortcut: rough estimate; swap for the model's tokenizer if limits get tight
MARK = " [...truncated]"


class ContextOverflow(RuntimeError):
    pass


__all__ = ["CHARS_PER_TOKEN", "ContextOverflow", "Evidence", "render", "tokens"]


def tokens(s: str) -> int:
    return -(-len(s) // CHARS_PER_TOKEN)


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;")


def _fence(e: Evidence, body: str) -> str:
    source = _esc(e.source).replace('"', "'")
    when = f"{e.published_at:%Y-%m-%dT%H:%M:%SZ}"
    return (
        f'<document id="{e.id}" source="{source}" published="{when}">\n'
        f"{_esc(e.title)}\n{body}\n</document>"
    )


def render(evidence: list[Evidence], budget: int) -> str:
    """All documents in at most `budget` tokens (estimated); long bodies are cut, never ids."""
    if not evidence:
        return ""
    fixed = sum(tokens(_fence(e, "")) + 1 for e in evidence)  # +1: join newline and rounding
    if fixed > budget:
        raise ContextOverflow(
            f"{len(evidence)} documents need {fixed} tokens for their headers alone; "
            f"the budget is {budget}. Retrieve fewer documents."
        )
    bodies = {e.id: _esc(e.text) for e in evidence}
    need = {e.id: tokens(bodies[e.id]) for e in evidence}
    alloc: dict[int, int] = {}
    left, remaining = len(evidence), budget - fixed
    for e in sorted(evidence, key=lambda e: need[e.id]):  # shortest first: they keep it all
        alloc[e.id] = min(need[e.id], remaining // left)
        remaining -= alloc[e.id]
        left -= 1
    parts = []
    for e in evidence:
        body = bodies[e.id]
        if alloc[e.id] < need[e.id]:
            room = alloc[e.id] * CHARS_PER_TOKEN - len(MARK) - CHARS_PER_TOKEN
            body = body[: max(room, 0)] + MARK
            log.info("truncated document %d from ~%d to ~%d tokens", e.id, need[e.id], alloc[e.id])
        parts.append(_fence(e, body))
    return "\n".join(parts)
