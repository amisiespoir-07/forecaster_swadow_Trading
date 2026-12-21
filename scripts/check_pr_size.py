"""C6: fail if a PR changes more than 400 lines (lock files and fixtures excluded).

Usage: python scripts/check_pr_size.py <base-ref>     e.g. origin/main
"""

import subprocess
import sys

LIMIT = 400
EXCLUDED = ("uv.lock", "poetry.lock", "requirements.lock", "tests/fixtures/", "evals/datasets/")


def count_changed(numstat: str) -> int:
    total = 0
    for line in numstat.splitlines():
        added, removed, path = line.split("\t", 2)
        if added == "-" or any(path == e or path.startswith(e) for e in EXCLUDED):
            continue  # binary file or excluded path
        total += int(added) + int(removed)
    return total


def main(base: str) -> int:
    numstat = subprocess.run(
        ["git", "diff", "--numstat", f"{base}...HEAD"], capture_output=True, text=True, check=True
    ).stdout
    n = count_changed(numstat)
    print(f"{n} changed lines (limit {LIMIT})")
    if n > LIMIT:
        print("PR too large: split it into smaller PRs (rule C6).")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "origin/main"))
