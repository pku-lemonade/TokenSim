"""Check formatting, imports and structural rules across the project."""

import argparse
import json
import subprocess
import sys
import tomllib
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .structure import Finding, deferred_reason, scan

ROOT = Path(__file__).resolve().parents[2]


def run_tool(root, module, *args):
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=root,
        capture_output=True,
        text=True,
    )


def lint(root, sources, files, policy):
    # Only checked, explained local imports can override the linter.
    run = run_tool(
        root, "ruff", "check", "--ignore-noqa", "--output-format", "json", *files
    )
    if run.returncode not in (0, 1):
        yield Finding("pyproject.toml", 1, "RUFF", run.stderr.strip())
        return
    for issue in json.loads(run.stdout):
        path = Path(issue["filename"]).relative_to(root)
        code = issue["code"] or "RUFF"
        row = issue["location"]["row"]
        if code == "PLC0415":
            lines = sources[path].splitlines()
            if reason := deferred_reason(lines, row, policy["optional-imports"]):
                yield Finding(str(path), row, code, reason, "exception")
                continue
        yield Finding(str(path), row, code, issue["message"])


def formatting(root, files):
    run = run_tool(root, "black", "--check", "--no-color", "--workers", "4", *files)
    if not run.returncode:
        return
    paths = [
        line.removeprefix("would reformat ")
        for line in run.stderr.splitlines()
        if line.startswith("would reformat ")
    ]
    for path in paths:
        yield Finding(path, 1, "BLACK", "Run Black on this file.")
    if not paths or run.returncode != 1:
        yield Finding("pyproject.toml", 1, "BLACK", run.stderr.strip())


def check(root):
    tool = tomllib.loads((root / "pyproject.toml").read_text())["tool"]
    paths = {
        p.relative_to(root)
        for pattern in tool["ruff"]["include"] + ["scripts/**/*.sh"]
        for p in root.glob(pattern)
        if p.is_file()
    }
    files = sorted(p for p in paths if p.suffix == ".py")
    if not files:
        raise ValueError("No Python files found in the configured scope.")
    sources = {p: (root / p).read_text(encoding="utf-8") for p in sorted(paths)}
    policy = tool["tokensim"]["quality"]
    results = list(scan(sources, policy))
    results.extend(lint(root, sources, files, policy))
    results.extend(formatting(root, files))
    return len(paths), sorted(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json", action="store_true", help="Emit all findings as JSON."
    )
    parser.add_argument(
        "--review", action="store_true", help="Show review items and exceptions."
    )
    args = parser.parse_args()
    try:
        count, findings = check(ROOT)
    except (ValueError, OSError, KeyError) as error:
        count, findings = 0, [Finding(".", 1, "CHECK", str(error))]
    levels = Counter(f.severity for f in findings)
    summary = dict(
        files=count,
        errors=levels["error"],
        review=levels["review"],
        exceptions=levels["exception"],
    )
    if args.json:
        print(
            json.dumps(
                dict(summary=summary, findings=[asdict(f) for f in findings]), indent=2
            )
        )
    else:
        for item in findings:
            if args.review or item.severity == "error":
                print(
                    f"{item.path}:{item.line} {item.code} [{item.severity}] {item.message}"
                )
        print("  ".join(f"{k}={v}" for k, v in summary.items()))
    return int(bool(levels["error"]))


if __name__ == "__main__":
    sys.exit(main())
