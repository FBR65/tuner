#!/usr/bin/env python
"""Fail if a credential-looking string is tracked by git."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PATTERNS = [
    (re.compile(r"sk-[A-Za-z0-9]{16,}"), "OpenAI-style API key"),
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "Hugging Face token"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "AWS access key id"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "private key"),
    (re.compile(r"(?i)(api[_-]?key|secret|password)\s*[:=]\s*['\"][^'\"]{8,}['\"]"), "inline credential"),
]
ALLOW = {
    "tools/secrets.py",  # this file contains the patterns themselves
    "tests/test_distill.py",  # uses a clearly fake sk-secret-123 fixture
}
TEXT_SUFFIXES = {".py", ".md", ".toml", ".json", ".jsonl", ".txt", ".html", ".yml", ".yaml", ".cfg", ""}


def main() -> int:
    files = subprocess.run(
        ["git", "ls-files"], capture_output=True, text=True, check=True
    ).stdout.split()
    hits: list[str] = []
    for name in files:
        if name in ALLOW or Path(name).suffix not in TEXT_SUFFIXES:
            continue
        try:
            text = Path(name).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for pattern, label in PATTERNS:
                if pattern.search(line):
                    hits.append(f"{name}:{lineno}: {label}")
    if hits:
        print("possible credentials in tracked files:", file=sys.stderr)
        print("\n".join(hits), file=sys.stderr)
        return 1
    print(f"secrets: {len(files)} tracked files scanned, none found")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
