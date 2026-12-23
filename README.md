# Forecaster

An AI agent that researches real-world questions, outputs a calibrated probability, locks the
forecast before the answer is known, and lets reality score it. Models run locally through
[Ollama](https://ollama.com), so there are no paid model APIs.

Build plan: `Forecasting_Project_Brief_v2.pdf` (7 phases). Rules for AI coding agents: [AGENTS.md](AGENTS.md).

## Run it (3 commands)

Needs Python 3.12+, GNU make, and Ollama running with the models in `.env.example` pulled.

```
make install                      # .venv + dependencies + pre-commit hooks
make check                        # lint, strict type check, tests with coverage
.venv/Scripts/python -m forecaster  # startup check against your local Ollama (macOS/Linux: .venv/bin/python)
```

Optional: copy `.env.example` to `.env` to change models or the Ollama URL.
From Phase 2, `make up` starts Postgres + pgvector (needs Docker). Then `make migrate`.

Test UI for Phases 1-4 (this PC only): `.venv/Scripts/python -m pip install -e ".[ui]"`, then
`.venv/Scripts/python -m streamlit run ui/app.py`.

## Guardrails

| Check | Where |
|---|---|
| Lint, format, `mypy --strict`, coverage >= 85% | `make check`, CI |
| Secret scan (gitleaks) | pre-commit hook, CI |
| PR size <= 400 lines | CI (`scripts/check_pr_size.py`) |
| Dependency audit | `make audit`, CI |
| Guardrail tests (CODEOWNERS, CI steps, thresholds) | `tests/guardrails/` |
| Protected paths need senior review | `.github/CODEOWNERS` |
