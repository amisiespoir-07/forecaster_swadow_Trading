"""Guardrails that guard the guardrails: if someone (or an agent) removes one, CI fails."""

import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def protected_paths() -> list[str]:
    block = (ROOT / "AGENTS.md").read_text().split("A4:", 1)[1].split("- A5:", 1)[0]
    return re.findall(r"[\w./-]+\.py|[\w./-]+/", block.split(":", 1)[1])


def test_agents_md_lists_protected_paths() -> None:
    paths = protected_paths()
    assert "migrations/" in paths and "tests/guardrails/" in paths and len(paths) >= 7


def test_codeowners_covers_every_protected_path() -> None:
    owners = (ROOT / ".github" / "CODEOWNERS").read_text()
    missing = [p for p in protected_paths() if f"/{p}" not in owners]
    assert not missing, f"CODEOWNERS is missing protected paths: {missing}"


def test_claude_md_imports_agents_md() -> None:
    assert "@AGENTS.md" in (ROOT / "CLAUDE.md").read_text()


def test_ci_runs_every_required_check() -> None:
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    for step in (
        "make lint",
        "make typecheck",
        "make test",
        "make audit",
        "check_pr_size.py",
        "gitleaks git",
        "pgvector/pgvector",  # schema guardrails need a real Postgres in CI
    ):
        assert step in ci, f"CI no longer runs: {step}"


def test_coverage_floor_and_strict_mypy_not_lowered() -> None:
    cfg = (ROOT / "pyproject.toml").read_text()
    assert re.search(r"fail_under\s*=\s*(8[5-9]|9\d|100)\b", cfg)
    assert re.search(r"strict\s*=\s*true", cfg)


def test_env_file_is_ignored() -> None:
    assert ".env" in (ROOT / ".gitignore").read_text().split()


def _pr_size_module():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(
        "check_pr_size", ROOT / "scripts" / "check_pr_size.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pr_size_counts_and_excludes() -> None:
    mod = _pr_size_module()
    numstat = "300\t50\tsrc/a.py\n10\t0\tuv.lock\n-\t-\timg.png\n90\t0\ttests/fixtures/x.json\n"
    assert mod.count_changed(numstat) == 350
    assert mod.count_changed("401\t0\tsrc/big.py") > mod.LIMIT
