"""Dataset preparation and validation.

The validator exists because Part 3 of the source series shows the real failure mode: training
runs that look fine but learn nothing because the prompt was not masked, the answer was empty,
or the chat template silently differed between examples.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from tuner.hardware import ModelEstimate  # noqa: F401  (re-exported for callers)

Encode = Callable[[str], list[int]]
Render = Callable[[list[dict[str, str]]], tuple[str, str]]

ROLE_ORDER = ("system", "user", "assistant")


@dataclass(frozen=True)
class Issue:
    severity: str
    code: str
    message: str
    line: int | None = None
    sample: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "line": self.line,
            "sample": self.sample,
        }


@dataclass
class Report:
    issues: list[Issue] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    n_examples: int = 0

    @property
    def blocked(self) -> bool:
        return any(i.severity == "error" for i in self.issues)

    def by_code(self, code: str) -> list[Issue]:
        return [i for i in self.issues if i.code == code]

    def as_dict(self) -> dict[str, Any]:
        return {
            "blocked": self.blocked,
            "n_examples": self.n_examples,
            "stats": self.stats,
            "issues": [i.as_dict() for i in self.issues],
        }


def _jinja_render(template: str, messages: list[dict[str, str]], add_generation_prompt: bool = False) -> str:
    try:
        from jinja2 import Environment

        env = Environment(autoescape=False)
        env.filters.setdefault("tojson", lambda v: _json_dumps(v))
        # helpers that transformers injects when it renders templates (Granite uses strftime_now)
        env.globals["strftime_now"] = lambda fmt="%Y-%m-%d": _now().strftime(fmt)
        env.globals["raise_exception"] = _raise_template_error
        return env.from_string(template).render(
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            bos_token="",
            eos_token="",
            # Deliberately NOT passing enable_thinking: in Qwen3's template `enable_thinking=false`
            # renders an *empty* think block, and other families use the opposite convention.
            # Not defining it means "whatever this template does by default" - which is also what
            # inference does when nobody sets it, so training and serving stay identical.
        )
    except ImportError:  # pragma: no cover - jinja2 ships with transformers
        return "".join(f"<|{m['role']}|>{m['content']}" for m in messages)


def _json_dumps(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False)


def _now() -> Any:
    from datetime import datetime

    return datetime.now()


def _raise_template_error(message: str) -> Any:
    raise ValueError(f"chat template error: {message}")


def _fallback_marker_render(messages: list[dict[str, str]]) -> str:
    return "".join(f"<|{m['role']}|>{m['content']}" for m in messages)


def make_renderer(chat_template: str | None) -> Render:
    """Return `render(messages) -> (prompt, answer)`.

    The prompt is the conversation without the final answer, rendered with
    `add_generation_prompt=True` - exactly how the model sees it at inference time. Rendering an
    empty assistant turn instead would produce a *closed* turn (and, on Qwen3, a ` think` block).
    """

    def render(messages: list[dict[str, str]]) -> tuple[str, str]:
        if not messages:
            raise ValueError("empty conversation")
        last = messages[-1]
        if last.get("role") != "assistant":
            raise ValueError("conversation must end with an assistant turn")
        answer = last.get("content", "")
        head = list(messages[:-1])
        if chat_template:
            prompt = _jinja_render(chat_template, head, add_generation_prompt=True)
        else:
            prompt = _fallback_marker_render(head) + "<|assistant|>"
        return prompt, answer

    return render


def _prompt_answer(example: dict[str, Any], fmt: str, render: Render | None) -> tuple[str, str]:
    if fmt == "chat":
        messages = example.get("messages") or []
        if not messages:
            raise ValueError("chat example without 'messages'")
        if render is None:
            raise ValueError("chat format requires a chat template")
        return render(messages)
    if fmt == "qa":
        return f"Q: {example['question']}\nA: ", str(example["answer"])
    if fmt == "completion":
        return str(example["prompt"]), str(example["completion"])
    raise ValueError(f"unknown format {fmt!r}")


def encode_examples(
    examples: Sequence[dict[str, Any]],
    fmt: str,
    chat_template: str | None,
    encode: Encode,
) -> list[dict[str, list[int]]]:
    render = make_renderer(chat_template) if fmt == "chat" else None
    out: list[dict[str, list[int]]] = []
    for example in examples:
        prompt, answer = _prompt_answer(example, fmt, render)
        prompt_ids = encode(prompt)
        answer_ids = encode(answer)
        out.append(
            {
                "input_ids": prompt_ids + answer_ids,
                "labels": [-100] * len(prompt_ids) + answer_ids,
            }
        )
    return out


def _percentile(values: list[int], q: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _collapsed(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower())


def validate(
    examples: Sequence[dict[str, Any]],
    fmt: str,
    chat_template: str | None,
    encode: Encode,
    eval_examples: Sequence[dict[str, Any]] | None = None,
) -> Report:
    rep = Report(n_examples=len(examples))
    render: Render | None = None

    if fmt == "chat" and not chat_template:
        rep.issues.append(
            Issue(
                "error",
                "template_missing",
                "dataset is chat-formatted but the model has no chat template; use fmt=completion "
                "or pick a model that ships a template (silently applying a foreign template would "
                "train on tokens the model never saw).",
            )
        )
        return rep

    if fmt == "chat":
        render = make_renderer(chat_template)

    signatures: dict[tuple[str, ...], int] = {}
    seen: dict[str, int] = {}
    lengths: list[int] = []
    answer_lengths: list[int] = []
    collapsed: dict[str, int] = {}

    for i, example in enumerate(examples, start=1):
        try:
            prompt, answer = _prompt_answer(example, fmt, render)
        except (KeyError, ValueError, TypeError) as exc:
            rep.issues.append(Issue("error", "malformed", f"{exc} ({i}. example)", line=i))
            continue

        if fmt == "chat":
            roles = tuple(m.get("role", "?") for m in example["messages"])
            signatures[roles] = signatures.get(roles, 0) + 1

        prompt_ids = encode(prompt)
        answer_ids = encode(answer)
        lengths.append(len(prompt_ids) + len(answer_ids))
        answer_lengths.append(len(answer_ids))
        if not answer_ids:
            rep.issues.append(
                Issue(
                    "error",
                    "answer_empty",
                    "answer produces zero tokens, so this example contributes no loss "
                    "(the silent empty-training failure).",
                    line=i,
                    sample=answer[:80],
                )
            )
        if len(answer_ids) <= 2 and len(answer) > 4:
            rep.issues.append(
                Issue(
                    "warning",
                    "answer_short",
                    f"answer is {len(answer)} chars but only {len(answer_ids)} tokens - check the tokenizer.",
                    line=i,
                )
            )
        key = _normalise(answer)
        if key in seen:
            rep.issues.append(
                Issue(
                    "warning",
                    "duplicate",
                    f"duplicate answer, first seen at line {seen[key]}",
                    line=i,
                    sample=answer[:80],
                )
            )
        else:
            seen[key] = i

        collapsed_key = _collapsed(answer)
        if collapsed_key in collapsed and collapsed[collapsed_key] != i:
            rep.issues.append(
                Issue(
                    "warning",
                    "token_collapse",
                    f"answers at line {collapsed[collapsed_key]} and {i} differ only in whitespace; "
                    "they likely tokenize identically - one of them is probably a typo.",
                    line=i,
                    sample=answer[:80],
                )
            )
        collapsed.setdefault(collapsed_key, i)

    if len(signatures) > 1:
        shapes = ", ".join(f"{len(s)} turns x{n}" for s, n in signatures.items())
        rep.issues.append(
            Issue(
                "error",
                "template_inconsistent",
                f"conversations have inconsistent turn structures ({shapes}); mixing them trains "
                "contradictory formats.",
            )
        )

    if eval_examples:
        eval_keys = set()
        for example in eval_examples:
            try:
                _, answer = _prompt_answer(example, fmt, render)
            except (KeyError, ValueError, TypeError):
                continue
            eval_keys.add(_normalise(answer))
        for i, example in enumerate(examples, start=1):
            try:
                _, answer = _prompt_answer(example, fmt, render)
            except (KeyError, ValueError, TypeError):
                continue
            if _normalise(answer) in eval_keys:
                rep.issues.append(
                    Issue(
                        "error",
                        "leakage",
                        "answer also occurs in the eval split - evaluation would be meaningless.",
                        line=i,
                        sample=answer[:80],
                    )
                )

    rep.stats = {
        "p50": _percentile(lengths, 0.5),
        "p95": _percentile(lengths, 0.95),
        "max": max(lengths) if lengths else 0,
        "answer_p50": _percentile(answer_lengths, 0.5),
        "answer_max": max(answer_lengths) if answer_lengths else 0,
        "recommended_max_seq_len": min(4096, max(64, _percentile(lengths, 0.95) * 2)),
        "duplicates": len(rep.by_code("duplicate")),
        "errors": sum(1 for i in rep.issues if i.severity == "error"),
        "warnings": sum(1 for i in rep.issues if i.severity == "warning"),
    }
    return rep


def collate(samples: Sequence[dict[str, list[int]]], pad_token_id: int) -> dict[str, Any]:
    """Right-pad to the longest sample *in this batch* (not to max_seq_len)."""
    import torch

    max_len = max(len(s["input_ids"]) for s in samples)
    input_ids, labels, mask = [], [], []
    for s in samples:
        pad = max_len - len(s["input_ids"])
        input_ids.append(list(s["input_ids"]) + [pad_token_id] * pad)
        labels.append(list(s["labels"]) + [-100] * pad)
        mask.append([1] * len(s["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
    }


def load_jsonl(path: str) -> list[dict[str, Any]]:
    import json
    from pathlib import Path

    rows: list[dict[str, Any]] = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{i}: invalid JSON ({exc.msg})") from exc
    return rows


def detect_format(examples: Sequence[dict[str, Any]]) -> str:
    if not examples:
        raise ValueError("empty dataset")
    first = examples[0]
    if "messages" in first:
        return "chat"
    if "question" in first and "answer" in first:
        return "qa"
    if "prompt" in first and "completion" in first:
        return "completion"
    raise ValueError(
        "unknown dataset format: expected {'messages': [...]}, {'question','answer'} or "
        "{'prompt','completion'}"
    )
