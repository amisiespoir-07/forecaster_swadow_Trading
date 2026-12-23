"""Embeddings through local Ollama (/api/embed). Stubbed: no live model (A7)."""

import json
from typing import Any

import httpx
import pytest

from forecaster.llm.embed import embed
from forecaster.llm.gateway import LLMError, LLMTimeout, ModelNotAllowed, ProviderError
from forecaster.retrieval.asof import DIM

MODEL = "nomic-embed-text"


def client(response: Any) -> tuple[httpx.AsyncClient, list[dict[str, Any]]]:
    sent: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        if isinstance(response, Exception):
            raise response
        assert isinstance(response, httpx.Response)
        return response

    return httpx.AsyncClient(transport=httpx.MockTransport(handler)), sent


async def run(
    http: httpx.AsyncClient, texts: list[str], kind: str = "document", model: str = MODEL
) -> Any:
    return await embed(
        http,
        base_url="http://ollama.test",
        model=model,
        allowed=[MODEL],
        texts=texts,
        kind=kind,  # type: ignore[arg-type]
    )


async def test_documents_and_queries_get_their_task_prefix() -> None:
    http, sent = client(httpx.Response(200, json={"embeddings": [[0.1] * DIM, [0.2] * DIM]}))
    vecs = await run(http, ["a", "b"])
    assert [len(v) for v in vecs] == [DIM, DIM]
    assert sent[0] == {"model": MODEL, "input": ["search_document: a", "search_document: b"]}

    http, sent = client(httpx.Response(200, json={"embeddings": [[0.1] * DIM]}))
    await run(http, ["rates?"], kind="query")
    assert sent[0]["input"] == ["search_query: rates?"]


async def test_no_texts_means_no_call() -> None:
    http, sent = client(httpx.Response(500))
    assert await run(http, []) == []
    assert sent == []


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({"embeddings": [[0.1] * 5]}, "768"),
        ({"embeddings": []}, "1 texts"),
        ({}, "1 texts"),
    ],
)
async def test_wrong_shapes_are_refused(body: dict[str, Any], message: str) -> None:
    http, _ = client(httpx.Response(200, json=body))
    with pytest.raises(LLMError, match=message):
        await run(http, ["a"])


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(500), ProviderError),
        (httpx.ReadTimeout("slow"), LLMTimeout),
        (httpx.ConnectError("refused"), ProviderError),
    ],
)
async def test_failures_reuse_the_gateway_errors(response: Any, error: type[Exception]) -> None:
    http, _ = client(response)
    with pytest.raises(error):
        await run(http, ["a"])


async def test_model_outside_the_allow_list_is_refused() -> None:
    http, sent = client(httpx.Response(200, json={}))
    with pytest.raises(ModelNotAllowed):
        await run(http, ["a"], model="bge-m3")
    assert sent == []
