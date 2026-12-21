"""T1.4: startup checks. Ollama is stubbed with httpx.MockTransport (no network, rule A7)."""

import logging

import httpx
import pytest

from forecaster.__main__ import main
from forecaster.config import Settings
from forecaster.startup import StartupError, run_startup_checks

# Fake on purpose: must never show up in logs or errors.
FAKE_KEY = "dummy-news-key-for-tests-0001"  # gitleaks:allow


def ollama_stub(installed: list[str], up: bool = True) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        if not up:
            raise httpx.ConnectError("connection refused", request=request)
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.40.21"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": n} for n in installed]})
        return httpx.Response(404)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def settings(**kw: object) -> Settings:
    base: dict[str, object] = {"models": "qwen3:8b,gemma4:e4b", "embed_model": "nomic-embed-text"}
    return Settings(_env_file=None, **(base | kw))  # type: ignore[arg-type]


ALL = ["qwen3:8b", "gemma4:e4b", "nomic-embed-text:latest"]


def test_model_list_parsing() -> None:
    s = settings(models=" qwen3:8b , ,gemma4:e4b ")
    assert s.model_list == ["qwen3:8b", "gemma4:e4b"]
    assert s.required_models == ["qwen3:8b", "gemma4:e4b", "nomic-embed-text"]


async def test_placeholder_key_fails_naming_env_var() -> None:
    with pytest.raises(StartupError, match="FORECASTER_NEWS_API_KEY") as e:
        await run_startup_checks(settings(news_api_key="changeme"), ollama_stub(ALL))
    assert "changeme" not in str(e.value)


async def test_ollama_down_gives_clear_error() -> None:
    with pytest.raises(StartupError, match=r"Cannot reach Ollama.*FORECASTER_OLLAMA_URL"):
        await run_startup_checks(settings(), ollama_stub(ALL, up=False))


async def test_missing_model_is_named() -> None:
    with pytest.raises(StartupError, match=r"gemma4:e4b.*ollama pull"):
        await run_startup_checks(settings(), ollama_stub(["qwen3:8b", "nomic-embed-text"]))


async def test_ok_and_logs_hold_no_key_material(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    s = settings(news_api_key=FAKE_KEY)
    await run_startup_checks(s, ollama_stub(ALL))
    assert "startup ok" in caplog.text
    assert FAKE_KEY not in caplog.text
    assert FAKE_KEY not in repr(s) and FAKE_KEY not in str(s.model_dump())


async def test_main_returns_1_without_leaking(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("FORECASTER_NEWS_API_KEY", "your-key-here")
    assert await main() == 1
    assert "FORECASTER_NEWS_API_KEY" in caplog.text
    assert "your-key-here" not in caplog.text
