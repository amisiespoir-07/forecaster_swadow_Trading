"""Startup checks: fail loudly, name the env var, never reveal a secret's value."""

import logging

import httpx
from pydantic import SecretStr

from forecaster.config import Settings

log = logging.getLogger(__name__)

PLACEHOLDERS = {
    "",
    "changeme",
    "change-me",
    "your-key-here",
    "your_api_key",
    "placeholder",
    "todo",
    "xxx",
    "replace-me",
}


class StartupError(RuntimeError):
    pass


def check_secrets(settings: Settings) -> None:
    for name, value in settings:
        if not isinstance(value, SecretStr):
            continue
        if value.get_secret_value().strip().lower() in PLACEHOLDERS:
            raise StartupError(
                f"FORECASTER_{name.upper()} is set to a placeholder value. "
                "Put the real key in .env, or unset the variable if you don't use it."
            )


def _installed(tags: dict[str, object]) -> set[str]:
    names: set[str] = set()
    for m in tags.get("models", []):  # type: ignore[attr-defined]
        name = str(m["name"])
        names.add(name)
        names.add(name.removesuffix(":latest"))
    return names


async def check_ollama(settings: Settings, client: httpx.AsyncClient) -> None:
    url = settings.ollama_url.rstrip("/")
    try:
        version = (await client.get(f"{url}/api/version", timeout=5)).json()["version"]
        tags = (await client.get(f"{url}/api/tags", timeout=10)).json()
    except (httpx.HTTPError, KeyError, ValueError) as e:
        raise StartupError(
            f"Cannot reach Ollama at {url} ({type(e).__name__}). Start Ollama, or fix "
            "FORECASTER_OLLAMA_URL."
        ) from e
    missing = [m for m in settings.required_models if m not in _installed(tags)]
    if missing:
        raise StartupError(
            f"Models in FORECASTER_MODELS / FORECASTER_EMBED_MODEL are not downloaded: "
            f"{', '.join(missing)}. Run: ollama pull <model>"
        )
    log.info("startup ok: ollama %s, models %s", version, ", ".join(settings.required_models))


async def run_startup_checks(settings: Settings, client: httpx.AsyncClient) -> None:
    check_secrets(settings)
    await check_ollama(settings, client)
