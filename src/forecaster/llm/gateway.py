"""T4.1 LLM gateway: the only way the app talks to a model.

Local Ollama only (no paid APIs), so the brief's "spend cap" is a per-run token budget.
Every call, cache hits included, is passed to on_call so it can become an llm_calls row.
"""

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError
from sqlalchemy import Connection, text

from forecaster.lock.canonical import record_hash

Message = dict[str, Any]


class LLMError(RuntimeError):
    pass


class AuthError(LLMError):
    pass


class RateLimited(LLMError):
    pass


class ProviderError(LLMError):
    pass


class LLMTimeout(LLMError):
    pass


class InvalidOutput(LLMError):
    pass


class BudgetExceeded(LLMError):
    pass


class ModelNotAllowed(LLMError):
    pass


@dataclass(frozen=True)
class CallRecord:
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    cache_hit: bool


@dataclass(frozen=True)
class Completion[T: BaseModel]:
    output: T | None
    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: int = 0
    cache_hit: bool = False


class Gateway:
    # shortcut: the cache lives in memory for one run; persist it if runs need to share it.
    def __init__(
        self,
        http: httpx.AsyncClient,
        *,
        base_url: str,
        allowed_models: Sequence[str],
        token_budget: int,
        on_call: Callable[[CallRecord], None],
        timeout_s: float = 120.0,
    ) -> None:
        self._http = http
        self._base = base_url.rstrip("/")
        self._allowed = list(allowed_models)
        self._budget = token_budget
        self._on_call = on_call
        self._timeout = timeout_s
        self._cache: dict[str, Completion[Any]] = {}
        self.tokens_used = 0

    async def complete[T: BaseModel](
        self,
        messages: Sequence[Message],
        schema: type[T] | None,
        model: str,
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> Completion[T]:
        if model not in self._allowed:
            allowed = ", ".join(self._allowed)
            raise ModelNotAllowed(f"model {model!r} is not in FORECASTER_MODELS ({allowed})")
        key = record_hash(
            {
                "model": model,
                "messages": list(messages),
                "schema": schema.model_json_schema() if schema else None,
                "tools": list(tools or []),
            }
        )
        if key in self._cache:
            self._on_call(CallRecord(model, 0, 0, 0, cache_hit=True))
            hit: Completion[T] = replace(
                self._cache[key], input_tokens=0, output_tokens=0, latency_ms=0, cache_hit=True
            )
            return hit

        c: Completion[T] = await self._send(model, messages, schema, tools)
        if schema and not c.tool_calls:
            try:
                c = replace(c, output=schema.model_validate_json(c.text))
            except ValidationError as first:
                retry = [
                    *messages,
                    {"role": "assistant", "content": c.text},
                    {
                        "role": "user",
                        "content": f"Your reply was not valid JSON for the required schema: "
                        f"{first.errors(include_url=False)}. Reply with JSON only.",
                    },
                ]
                c = await self._send(model, retry, schema, tools)
                try:
                    c = replace(c, output=schema.model_validate_json(c.text))
                except ValidationError as second:
                    raise InvalidOutput(
                        f"{model} returned output that failed the {schema.__name__} schema "
                        f"twice: {second.errors(include_url=False)}"
                    ) from second
        self._cache[key] = c
        return c

    async def _send(
        self,
        model: str,
        messages: Sequence[Message],
        schema: type[BaseModel] | None,
        tools: Sequence[dict[str, Any]] | None,
    ) -> Completion[Any]:
        if self.tokens_used >= self._budget:
            raise BudgetExceeded(
                f"run used {self.tokens_used} of {self._budget} tokens; "
                f"stopped before calling {model}"
            )
        body: dict[str, Any] = {"model": model, "messages": list(messages), "stream": False}
        if schema:
            body["format"] = schema.model_json_schema()
        if tools:
            body["tools"] = list(tools)
        start = time.perf_counter()
        try:
            r = await self._http.post(f"{self._base}/api/chat", json=body, timeout=self._timeout)
        except httpx.TimeoutException as e:
            raise LLMTimeout(f"{model} timed out after {self._timeout:g}s") from e
        except httpx.TransportError as e:
            raise ProviderError(f"cannot reach Ollama at {self._base}: {e}") from e
        raise_for_status(r, model)
        data = r.json()
        msg = data["message"]
        rec = CallRecord(
            model,
            int(data.get("prompt_eval_count", 0)),
            int(data.get("eval_count", 0)),
            round((time.perf_counter() - start) * 1000),
            cache_hit=False,
        )
        self.tokens_used += rec.input_tokens + rec.output_tokens
        self._on_call(rec)
        return Completion(
            output=None,
            text=msg.get("content", ""),
            tool_calls=msg.get("tool_calls") or [],
            input_tokens=rec.input_tokens,
            output_tokens=rec.output_tokens,
            latency_ms=rec.latency_ms,
        )


def raise_for_status(r: httpx.Response, model: str) -> None:
    s = r.status_code
    if s < 400:
        return
    where = f"Ollama returned {s} for {model}"
    if s in (401, 403):
        raise AuthError(f"{where}: credentials rejected (check any proxy in front of Ollama)")
    if s == 429:
        raise RateLimited(f"{where}: rate limited, try again later")
    if s >= 500:
        raise ProviderError(f"{where}: server error: {r.text[:200]}")
    raise LLMError(f"{where}: {r.text[:200]}")


def record_call(conn: Connection, rec: CallRecord, trace_id: int | None = None) -> int:
    """Write one llm_calls row (product rule: every LLM call is metered). Local cost is 0."""
    new_id: int = conn.execute(
        text(
            "INSERT INTO llm_calls (trace_id, model, input_tokens, output_tokens, latency_ms, "
            "cache_hit) VALUES (:t, :m, :i, :o, :l, :c) RETURNING id"
        ),
        {
            "t": trace_id,
            "m": rec.model,
            "i": rec.input_tokens,
            "o": rec.output_tokens,
            "l": rec.latency_ms,
            "c": rec.cache_hit,
        },
    ).scalar_one()
    return new_id
