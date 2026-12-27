#!/usr/bin/env python
"""Manual mutation testing for tools/legal_dataset.py: 5 plausible bugs, each must be killed.

A survivor means tests/test_legal_dataset_tool.py is blinder than claimed. The tree must be clean;
every mutant is restored from the in-memory original and the script re-checks git status.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST = "tests/test_legal_dataset_tool.py"

MUTANTS = [
    (
        "footnotes: authorialNote no longer skipped (commentary leaks into training text)",
        "tools/legal_dataset.py",
        'SKIP_TAGS = frozenset({"marker", "authorialNote", "note", "footnote"})',
        'SKIP_TAGS = frozenset({"marker", "note", "footnote"})',
        f"{TEST}::test_legislation_articles_extract_num_heading_and_text",
    ),
    (
        "chunking: size limit widened by 50 (truncation at training time)",
        "tools/legal_dataset.py",
        '        candidate = f"{current}\\n\\n{paragraph}" if current else paragraph\n'
        "        if len(candidate) <= size:",
        '        candidate = f"{current}\\n\\n{paragraph}" if current else paragraph\n'
        "        if len(candidate) <= size + 50:",
        f"{TEST}::test_paragraph_packing_respects_size",
    ),
    (
        "dedup: duplicate chunks are kept (double weight for boilerplate)",
        "tools/legal_dataset.py",
        "            if key in seen:",
        "            if False:",
        f"{TEST}::test_build_is_deterministic_and_deduplicates",
    ),
    (
        "split: every row lands in train (eval measures training data)",
        "tools/legal_dataset.py",
        "    n_eval = max(1, math.floor(len(ordered) * eval_ratio))"
        " if len(ordered) > 1 and eval_ratio > 0 else 0",
        "    n_eval = 0",
        f"{TEST}::test_build_writes_completion_rows_split_and_manifest",
    ),
    (
        "manifest: file hash is not the written payload (provenance lies)",
        "tools/legal_dataset.py",
        'written[name] = {"rows": len(subset), "sha256": hashlib.sha256(payload.encode()).hexdigest()}',
        'written[name] = {"rows": len(subset), "sha256": hashlib.sha256(b"").hexdigest()}',
        f"{TEST}::test_build_writes_completion_rows_split_and_manifest",
    ),
]


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def main() -> int:
    dirty = run(["git", "status", "--porcelain"]).stdout.strip()
    if dirty:
        print("working tree must be clean before mutation testing:\n" + dirty, file=sys.stderr)
        return 2
    survivors = 0
    for name, path, old, new, test in MUTANTS:
        target = ROOT / path
        original = target.read_text()
        if original.count(old) != 1:
            print(f"[MUTANT INVALID] {name}: pattern found {original.count(old)}x", file=sys.stderr)
            survivors += 1
            continue
        target.write_text(original.replace(old, new))
        try:
            proc = run([sys.executable, "-m", "pytest", "-x", "-q", test])
        finally:
            target.write_text(original)
        if proc.returncode == 0:
            survivors += 1
            print(f"[SURVIVED] {name}  -> {test}")
        else:
            reason = next(
                (ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("E ")), "failed"
            )
            print(f"[KILLED]   {name}  -> {test}  ({reason[:90]})")
    print(f"\n{len(MUTANTS) - survivors}/{len(MUTANTS)} mutants killed")
    if run(["git", "status", "--porcelain"]).stdout.strip():
        print("tree not restored", file=sys.stderr)
        return 2
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main())
