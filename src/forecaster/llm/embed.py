"""Embeddings from local Ollama for vector search (T3.3). Same allow-list and errors as the gateway.

nomic-embed-text expects a task prefix: "search_document: " for stored text and
"search_query: " for questions; mixing them up quietly lowers search quality.
"""

from collections.abc import Sequence
from typing import Literal

import httpx

from forecaster.llm.gateway import (
    LLMError,
    LLMTimeout,
    ModelNotAllowed,
    ProviderError,
    raise_for_status,
)
from forecaster.retrieval.asof import DIM

PREFIX = {"document": "search_document: ", "query": "search_query: "}


async def embed(
    http: httpx.AsyncClient,
    *,
    base_url: str,
    model: str,
    allowed: Sequence[str],
    texts: Sequence[str],
    kind: Literal["document", "query"],
    timeout_s: float = 60.0,
) -> list[list[float]]:
    # shortcut: not metered in llm_calls yet; add when embedding runs on a schedule.
    if model not in allowed:
        raise ModelNotAllowed(f"embedding model {model!r} is not allowed ({', '.join(allowed)})")
    if not texts:
        return []
    base = base_url.rstrip("/")
    try:
        r = await http.post(
            f"{base}/api/embed",
            json={"model": model, "input": [PREFIX[kind] + t for t in texts]},
            timeout=timeout_s,
        )
    except httpx.TimeoutException as e:
        raise LLMTimeout(f"{model} timed out after {timeout_s:g}s") from e
    except httpx.TransportError as e:
        raise ProviderError(f"cannot reach Ollama at {base}: {e}") from e
    raise_for_status(r, model)
    vecs = r.json().get("embeddings") or []
    if len(vecs) != len(texts):
        raise LLMError(f"{model} returned {len(vecs)} embeddings for {len(texts)} texts")
    if any(len(v) != DIM for v in vecs):
        raise LLMError(f"{model} returned embeddings that are not {DIM}-dimensional")
    return [[float(x) for x in v] for v in vecs]
