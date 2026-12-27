"""Dataset builders: turn raw material into training pairs, with provenance and a judge filter.

Four sources (documents, CSV, chat logs, augmentation) share the same rules: cost limit before the
first paid call, no silent filling of gaps, dedup, and a report that says what was dropped and why.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tuner.evaluate import parse_json_answer

ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "ai": "assistant",
    "assistant": "assistant",
    "bot": "assistant",
    "system": "system",
}
WORD_RE = re.compile(r"[a-zA-ZäöüÄÖÜß0-9]+")


@dataclass
class DatasetReport:
    kind: str
    source: str
    path: str
    written: int = 0
    dropped: int = 0
    reasons: dict[str, int] = field(default_factory=dict)
    cost_usd: float = 0.0
    usage: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    split: dict[str, int] | None = None

    def drop(self, reason: str) -> None:
        self.dropped += 1
        self.reasons[reason] = self.reasons.get(reason, 0) + 1

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _words(text: str) -> set[str]:
    return {w.lower() for w in WORD_RE.findall(text) if len(w) > 2}


def near_duplicate(a: str, b: str, threshold: float = 0.8) -> bool:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return False
    return len(wa & wb) / len(wa | wb) >= threshold


def chunk_text(text: str, size: int = 1200, overlap: int = 150) -> list[str]:
    """Paragraph-aware chunks. Each chunk stays <= size, including the carried overlap."""
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    budget = max(100, size - overlap)
    base: list[str] = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 2 <= budget:
            current = f"{current}\n\n{para}".strip()
            continue
        if current:
            base.append(current)
        if len(para) <= budget:
            current = para
            continue
        start = 0
        while start < len(para):
            base.append(para[start : start + budget])
            start += budget
        current = ""
    if current:
        base.append(current)
    if overlap <= 0:
        return base
    carried = []
    for i, chunk in enumerate(base):
        prefix = base[i - 1][-overlap:] if i else ""
        carried.append((prefix + chunk).strip() if prefix else chunk)
    return carried


def _read_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from subprocess import run

        proc = run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"pdftotext failed for {path}: {proc.stderr[:200]}")
        return proc.stdout
    return path.read_text(encoding="utf-8", errors="ignore")


DOC_PROMPT = (
    "Frage generieren. Aus dem folgenden Text {n} Frage-Antwort-Paare. "
    "Die Antwort muss ausschliesslich aus dem Text ableitbar sein, kurz und in derselben Sprache. "
    'Antworte NUR mit JSON: {{"items":[{{"question":"...","answer":"..."}}]}}\n\nText:\n<<<CHUNK>>>'
)


def from_docs(
    paths: Sequence[str | Path],
    teacher: Any,
    out: str | Path,
    questions_per_chunk: int = 2,
    judge_threshold: int = 3,
    max_cost_usd: float | None = None,
    chunk_size: int = 1200,
    max_chunks: int | None = None,
    seed: int = 0,
) -> DatasetReport:
    if max_cost_usd is None:
        raise ValueError("max_cost_usd is required: no paid dataset build without a spending limit")
    from tuner.data import load_jsonl  # noqa: F401  (keeps the module import graph unchanged)
    from tuner.distill import estimate_cost

    report = DatasetReport(kind="from-docs", source=",".join(str(p) for p in paths), path=str(out))
    chunks: list[tuple[str, str, int]] = []
    for p in paths:
        for i, chunk in enumerate(chunk_text(_read_text(Path(p)), size=chunk_size)):
            chunks.append((str(p), chunk, i))
    if max_chunks:
        chunks = chunks[:max_chunks]
    prompts = [DOC_PROMPT.format(n=questions_per_chunk).replace("<<<CHUNK>>>", c) for _, c, _ in chunks]
    cost = estimate_cost(prompts, teacher.cfg) if getattr(teacher, "cfg", None) else 0.0
    if cost > max_cost_usd:
        raise ValueError(f"estimated cost ${cost:.4f} exceeds max_cost_usd ${max_cost_usd:.4f}")
    report.cost_usd = cost

    kept: list[dict[str, Any]] = []
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for (src, chunk, index), prompt in zip(chunks, prompts, strict=True):
            try:
                raw = teacher.complete(prompt)
            except RuntimeError:
                report.drop("teacher_error")
                continue
            payload = parse_json_answer(raw) or {}
            items = payload.get("items") or []
            if not items:
                report.drop("parse_error")
                continue
            chunk_words = _words(chunk)
            for item in items[:questions_per_chunk]:
                question = str(item.get("question", "")).strip()
                answer = str(item.get("answer", "")).strip()
                if not question or not answer:
                    report.drop("empty_item")
                    continue
                answer_words = _words(answer)
                grounded = bool(answer_words) and len(answer_words & chunk_words) / len(answer_words) >= 0.6
                if not grounded:
                    report.drop("ungrounded")
                    continue
                if any(near_duplicate(answer, k["messages"][-1]["content"]) for k in kept):
                    report.drop("near_duplicate")
                    continue
                if not _judge_ok(question, answer, teacher, judge_threshold, report, source=chunk):
                    continue
                row = {
                    "messages": [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ],
                    "source": {"path": src, "chunk": index},
                    "provenance": {"generator": "from-docs", "teacher": _teacher_name(teacher)},
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept.append(row)
                report.written += 1
    report.usage = _usage(teacher)
    _guard_judge_drift(report)
    return report


CSV_PROMPT = "Extrahiere die Felder als JSON.\nDaten: {fields}\nFelder: {keys}\nAntworte nur mit JSON."


def from_csv(
    path: str | Path,
    prompt_template: str,
    keys: Sequence[str],
    out: str | Path,
    delimiter: str | None = None,
) -> DatasetReport:
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig")
    if delimiter is None:
        first = text.splitlines()[0] if text else ""
        delimiter = ";" if first.count(";") > first.count(",") else ","
    rows = list(csv.DictReader(text.splitlines(), delimiter=delimiter))
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = DatasetReport(kind="from-csv", source=str(p), path=str(out))
    with out_path.open("w", encoding="utf-8") as fh:
        for i, row in enumerate(rows, start=2):
            values = {k: _typed(row.get(k, "")) for k in keys}
            if any(v in ("", None) for v in values.values()):
                report.drop("empty_target")
                continue
            prompt = prompt_template
            for key, value in row.items():
                prompt = prompt.replace("{" + key + "}", str(value))
            prompt = prompt.replace("{fields}", json.dumps(row, ensure_ascii=False))
            prompt = prompt.replace("{keys}", ", ".join(keys))
            target = json.dumps(values, ensure_ascii=False, sort_keys=True)
            payload = {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": target},
                ],
                "source": {"path": str(p), "line": i},
                "provenance": {"generator": "from-csv", "keys": list(keys)},
            }
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
            report.written += 1
    return report


def _typed(value: str) -> Any:
    value = (value or "").strip()
    if not value:
        return ""
    try:
        number = float(value.replace(",", "."))
    except ValueError:
        return value
    return int(number) if number.is_integer() and "." not in value else number


def _normalise_messages(raw: Any) -> list[dict[str, str]] | None:
    if isinstance(raw, dict) and "conversation" in raw:
        raw = raw["conversation"]
        if isinstance(raw, list):
            return [
                {"role": ROLE_MAP.get(str(t.get("from", "")).lower(), ""), "content": str(t.get("value", ""))}
                for t in raw
                if isinstance(t, dict)
            ]
    if isinstance(raw, dict) and "messages" in raw:
        raw = raw["messages"]
    if not isinstance(raw, list):
        return None
    messages = []
    for turn in raw:
        if not isinstance(turn, dict):
            return None
        role = ROLE_MAP.get(str(turn.get("role", turn.get("from", ""))).lower(), "")
        content = str(turn.get("content", turn.get("value", ""))).strip()
        messages.append({"role": role, "content": content})
    return messages


def from_logs(path: str | Path, out: str | Path, min_chars: int = 2) -> DatasetReport:
    p = Path(path)
    report = DatasetReport(kind="from-logs", source=str(p), path=str(out))
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = p.read_text(encoding="utf-8")
    records: list[Any] = []
    if p.suffix == ".json":
        loaded = json.loads(text)
        records = loaded if isinstance(loaded, list) else [loaded]
    else:
        for line in text.splitlines():
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    report.drop("malformed")
    with out_path.open("w", encoding="utf-8") as fh:
        for record in records:
            messages = _normalise_messages(record)
            if not messages or len(messages) < 2:
                report.drop("malformed")
                continue
            if any(not m["role"] for m in messages):
                report.drop("malformed")
                continue
            messages = [m for m in messages if m["content"]]
            if len(messages) < 2 or messages[-1]["role"] != "assistant":
                report.drop("incomplete")
                continue
            if any(len(m["content"]) < min_chars for m in messages[-2:]):
                report.drop("too_short")
                continue
            fh.write(
                json.dumps(
                    {
                        "messages": messages,
                        "source": {"path": str(p)},
                        "provenance": {"generator": "from-logs"},
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            report.written += 1
    return report


AUGMENT_PROMPT = (
    "Variante. Formuliere die folgende Nutzerfrage um, ohne die Bedeutung zu aendern. "
    'Antworte NUR mit JSON: {{"question":"..."}}\n\nFrage: <<<Q>>>'
)


def augment(
    src: str | Path,
    teacher: Any,
    out: str | Path,
    variants: int = 2,
    judge_threshold: int = 3,
    max_cost_usd: float | None = None,
) -> DatasetReport:
    if max_cost_usd is None:
        raise ValueError("max_cost_usd is required: augmentation calls a paid teacher")
    rows = _load_rows(Path(src))
    report = DatasetReport(kind="augment", source=str(src), path=str(out))
    kept: list[str] = []
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            messages = row.get("messages") or []
            if len(messages) < 2:
                report.drop("malformed")
                continue
            question = str(messages[-2].get("content", ""))
            answer = str(messages[-1].get("content", ""))
            for _ in range(variants):
                prompt = AUGMENT_PROMPT.replace("<<<Q>>>", question)
                try:
                    raw = teacher.complete(prompt)
                except RuntimeError:
                    report.drop("teacher_error")
                    continue
                payload = parse_json_answer(raw) or {}
                variant = str(payload.get("question", "")).strip()
                if not variant:
                    report.drop("parse_error")
                    continue
                if near_duplicate(variant, question) or any(near_duplicate(variant, k) for k in kept):
                    report.drop("near_duplicate")
                    continue
                if not _judge_ok(variant, answer, teacher, judge_threshold, report):
                    continue
                kept.append(variant)
                pair = {
                    "messages": [
                        {"role": "user", "content": variant},
                        {"role": "assistant", "content": answer},
                    ],
                    "source": {"path": str(src), "augmented": True},
                    "provenance": {"generator": "augment", "teacher": _teacher_name(teacher)},
                }
                fh.write(json.dumps(pair, ensure_ascii=False) + "\n")
                report.written += 1
    report.usage = _usage(teacher)
    _guard_judge_drift(report)
    return report


def _judge_ok(
    question: str,
    answer: str,
    teacher: Any,
    threshold: int,
    report: DatasetReport,
    source: str | None = None,
) -> bool:
    from tuner.distill import judge, judge_grounded

    try:
        if source is not None:
            score = int(judge_grounded(question, answer, source, teacher)["score"])
        else:
            score = int(judge([{"prompt": question, "answer": answer}], teacher)["scores"][0])
    except ValueError:
        report.drop("judge_unparseable")
        return False
    if score < threshold:
        report.drop("judge_low")
        return False
    return True


def _guard_judge_drift(report: DatasetReport) -> None:
    judged = report.written + report.reasons.get("judge_low", 0) + report.reasons.get("judge_unparseable", 0)
    if judged > 0 and report.reasons.get("judge_unparseable", 0) / judged > 0.2:
        raise ValueError(
            f"{report.reasons['judge_unparseable']}/{judged} judge answers were unparseable "
            "(>20 %): the teacher does not follow the schema. Fix the prompt or the model before "
            "training on this data."
        )


def _usage(teacher: Any) -> dict[str, Any]:
    stats = getattr(teacher, "stats", None)
    return stats.as_dict() if stats is not None else {}


def _teacher_name(teacher: Any) -> str:
    cfg = getattr(teacher, "cfg", None)
    return getattr(cfg, "model", type(teacher).__name__)


def _load_rows(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        data = json.loads(text)
        return data if isinstance(data, list) else [data]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _split_key(row: dict[str, Any], key: str) -> str:
    messages = row.get("messages") or []
    if key == "user":
        return str(messages[0].get("content", "")) if messages else json.dumps(row, sort_keys=True)
    return str(row.get(key, json.dumps(row, sort_keys=True)))


def split_dataset(
    src: str | Path,
    train: str | Path,
    eval_path: str | Path,
    eval_ratio: float = 0.15,
    key: str = "user",
) -> dict[str, int]:
    """Deterministic, leakage-safe split: the same question always lands on the same side."""
    if not 0 < eval_ratio < 1:
        raise ValueError("eval_ratio must be in (0, 1)")
    rows = _load_rows(Path(src))
    ordered = sorted(rows, key=lambda r: hashlib.sha256(_split_key(r, key).encode()).hexdigest())
    n_eval = max(1, math.floor(len(ordered) * eval_ratio)) if len(ordered) > 1 else 0
    eval_rows, train_rows = ordered[:n_eval], ordered[n_eval:]
    for target, subset in ((train, train_rows), (eval_path, eval_rows)):
        p = Path(target)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in subset), encoding="utf-8")
    return {"train": len(train_rows), "eval": len(eval_rows)}
