"""`python -m forecaster`: run the startup checks against the real local setup."""

import asyncio
import logging
import sys

import httpx

from forecaster.config import Settings
from forecaster.startup import StartupError, run_startup_checks


async def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    try:
        # Ollama is local: a system proxy would answer for it with an empty 502
        async with httpx.AsyncClient(trust_env=False) as client:
            await run_startup_checks(Settings(), client)
    except StartupError as e:
        logging.getLogger("forecaster").error("%s", e)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(asyncio.run(main()))
