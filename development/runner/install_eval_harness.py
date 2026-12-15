"""Install the pinned zero-shot evaluation harness into the current environment.

``requirements-eval.txt`` pins lm-evaluation-harness to one commit. This step
installs it with the running interpreter, then checks that the installed
commit is the pinned one and that the install left torch unchanged (the
training stack must stay as ``scripts/install.sh`` built it).

Copied from the Fast16 development repository.

Usage:

  python development/runner/install_eval_harness.py --requirements SRC/requirements-eval.txt --out OUT.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

PIN = re.compile(r"^lm_eval\s*@\s*git\+\S+@([0-9a-f]{40})\s*$", re.MULTILINE)
# Runs in a fresh interpreter, so it sees what pip has just installed.
PROBE = (
    "import importlib.metadata as m, json\n"
    "def version(name):\n"
    "    try:\n"
    "        return m.version(name)\n"
    "    except m.PackageNotFoundError:\n"
    "        return None\n"
    "vcs = None\n"
    "if version('lm_eval'):\n"
    "    text = m.distribution('lm_eval').read_text('direct_url.json') or '{}'\n"
    "    vcs = json.loads(text).get('vcs_info')\n"
    "print(json.dumps({'torch': version('torch'), 'lm_eval': version('lm_eval'),"
    " 'vcs_info': vcs}))\n"
)


def pinned_commit(requirements_text: str) -> str:
    """The harness commit pinned in ``requirements-eval.txt``."""
    matches = PIN.findall(requirements_text)
    if len(matches) != 1:
        raise ValueError("requirements-eval.txt must pin lm_eval to one git commit")
    return matches[0]


def probe(python: str, run: Callable = subprocess.run) -> dict:
    output = run(
        [python, "-c", PROBE], capture_output=True, text=True, check=True
    ).stdout
    return json.loads(output.strip().splitlines()[-1])


def install(
    requirements: Path, python: str = sys.executable, run: Callable = subprocess.run
) -> tuple[bool, dict]:
    """Install the harness; return (checks passed, report)."""
    commit = pinned_commit(requirements.read_text())
    before = probe(python, run)
    run(
        [python, "-m", "pip", "install", "--quiet", "-r", str(requirements)],
        check=True,
    )
    after = probe(python, run)
    installed = (after["vcs_info"] or {}).get("commit_id")
    problems = []
    if after["lm_eval"] is None:
        problems.append("lm_eval is not installed")
    if installed != commit:
        problems.append(f"installed harness commit {installed}, pinned {commit}")
    if after["torch"] != before["torch"]:
        problems.append(f"torch changed from {before['torch']} to {after['torch']}")
    report = {
        "requirements": str(requirements),
        "pinned_commit": commit,
        "before": before,
        "after": after,
        "problems": problems,
    }
    return not problems, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    ok, report = install(args.requirements)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
