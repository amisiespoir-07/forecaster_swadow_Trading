"""T4.1 LLM gateway. Ollama is always a local stub here: no live model calls (A7)."""

import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel
from sqlalchemy import Engine, text

from forecaster.llm.gateway import (
    AuthError,
    BudgetExceeded,
    CallRecord,
    Gateway,
    InvalidOutput,
    LLMError,
    LLMTimeout,
    ModelNotAllowed,
    ProviderError,
    RateLimited,
    record_call,
)

MODEL = "qwen3:8b"
MSGS = [{"role": "user", "content": "Will it rain in Singapore tomorrow?"}]


class Answer(BaseModel):
    probability: float
    rationale: str


def reply(content: str, prompt_tokens: int = 10, out_tokens: int = 5, **message: Any) -> Any:
    body = {
        "message": {"role": "assistant", "content": content, **message},
        "prompt_eval_count": prompt_tokens,
        "eval_count": out_tokens,
    }
    return httpx.Response(200, json=body)


GOOD = json.dumps({"probability": 0.7, "rationale": "monsoon season"})


def gateway(
    *responses: Any, budget: int = 10_000
) -> tuple[Gateway, list[dict[str, Any]], list[CallRecord]]:
    sent: list[dict[str, Any]] = []
    calls: list[CallRecord] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        r = queue.pop(0)
        if isinstance(r, Exception):
            raise r
        assert isinstance(r, httpx.Response)
        return r

    gw = Gateway(
        httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        base_url="http://ollama.test",
        allowed_models=[MODEL],
        token_budget=budget,
        on_call=calls.append,
    )
    return gw, sent, calls


async def test_valid_json_is_parsed_and_metered() -> None:
    gw, sent, calls = gateway(reply(GOOD))
    c = await gw.complete(MSGS, Answer, MODEL)
    assert c.output == Answer(probability=0.7, rationale="monsoon season")
    assert (c.input_tokens, c.output_tokens, c.cache_hit) == (10, 5, False)
    assert sent[0]["model"] == MODEL
    assert sent[0]["stream"] is False
    assert sent[0]["format"] == Answer.model_json_schema()
    assert [(r.model, r.input_tokens, r.output_tokens, r.cache_hit) for r in calls] == [
        (MODEL, 10, 5, False)
    ]
    assert gw.tokens_used == 15


async def test_same_prompt_is_served_from_cache_and_still_metered() -> None:
    gw, sent, calls = gateway(reply(GOOD))
    first = await gw.complete(MSGS, Answer, MODEL)
    again = await gw.complete(MSGS, Answer, MODEL)
    assert again.output == first.output
    assert again.cache_hit
    assert len(sent) == 1
    assert [r.cache_hit for r in calls] == [False, True]
    assert gw.tokens_used == 15  # a cache hit costs nothing


async def test_invalid_json_is_retried_once_with_the_error() -> None:
    gw, sent, calls = gateway(reply("probably 70%"), reply(GOOD))
    c = await gw.complete(MSGS, Answer, MODEL)
    assert c.output is not None
    assert c.output.probability == 0.7
    assert len(sent) == 2
    assert sent[1]["messages"][-2] == {"role": "assistant", "content": "probably 70%"}
    assert "not valid JSON" in sent[1]["messages"][-1]["content"]
    assert len(calls) == 2  # both attempts metered


async def test_invalid_json_twice_raises() -> None:
    gw, sent, _ = gateway(reply("nope"), reply('{"probability": "high"}'))
    with pytest.raises(InvalidOutput, match=r"qwen3:8b .* twice"):
        await gw.complete(MSGS, Answer, MODEL)
    assert len(sent) == 2


@pytest.mark.parametrize(
    ("response", "error", "message"),
    [
        (httpx.Response(401), AuthError, r"401 .*credentials"),
        (httpx.Response(429), RateLimited, r"429 .*rate limited"),
        (httpx.Response(500, text="boom"), ProviderError, r"500 .*server error.*boom"),
        (httpx.Response(503), ProviderError, r"503 .*server error"),
        (httpx.Response(404, text="model not found"), LLMError, r"404 .*model not found"),
        (httpx.ReadTimeout("slow"), LLMTimeout, r"timed out after 120s"),
        (httpx.ConnectError("refused"), ProviderError, r"cannot reach Ollama at http://ollama"),
    ],
)
async def test_failures_raise_distinct_readable_errors(
    response: Any, error: type[Exception], message: str
) -> None:
    gw, _, calls = gateway(response)
    with pytest.raises(error, match=message):
        await gw.complete(MSGS, Answer, MODEL)
    assert calls == []  # nothing came back, so nothing to meter


async def test_model_outside_the_allow_list_is_refused_before_any_call() -> None:
    gw, sent, _ = gateway()
    with pytest.raises(ModelNotAllowed, match=r"llama3:70b.*FORECASTER_MODELS"):
        await gw.complete(MSGS, Answer, "llama3:70b")
    assert sent == []


async def test_token_budget_stops_the_run_cleanly() -> None:
    gw, sent, _ = gateway(reply(GOOD, 20, 10), budget=25)
    await gw.complete(MSGS, Answer, MODEL)
    other = [{"role": "user", "content": "And the day after?"}]
    with pytest.raises(BudgetExceeded, match=r"30 of 25 tokens"):
        await gw.complete(other, Answer, MODEL)
    assert len(sent) == 1


async def test_tool_calls_are_returned_unparsed() -> None:
    call = {"function": {"name": "search", "arguments": {"query": "rain"}}}
    gw, sent, _ = gateway(reply("", tool_calls=[call]))
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]
    c = await gw.complete(MSGS, Answer, MODEL, tools=tools)
    assert c.output is None
    assert c.tool_calls == [call]
    assert sent[0]["tools"] == tools


async def test_no_schema_returns_plain_text() -> None:
    gw, sent, _ = gateway(reply("hello"))
    c = await gw.complete(MSGS, None, MODEL)
    assert (c.output, c.text) == (None, "hello")
    assert "format" not in sent[0]


def test_record_call_writes_an_llm_calls_row(db: Engine) -> None:
    rec = CallRecord(MODEL, 10, 5, 42, False)
    with db.begin() as c:
        new_id = record_call(c, rec)
        row = c.execute(text("SELECT * FROM llm_calls WHERE id = :i"), {"i": new_id}).one()
    assert (row.model, row.input_tokens, row.output_tokens, row.latency_ms) == (MODEL, 10, 5, 42)
    assert (row.cache_hit, row.cost_usd, row.trace_id) == (False, 0, None)
