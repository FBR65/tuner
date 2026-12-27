"""Quality evaluation: does the fine-tune actually help?

Loss is not quality. This module answers three questions with numbers:
1. exact match on the target format (normalised),
2. per-field accuracy for JSON-style outputs (the SMS-extraction case from Part 3),
3. paired comparison against the base model with a bootstrap confidence interval.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from dataclasses import field as dc_field
from pathlib import Path
from typing import Any

NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def parse_json_answer(text: str) -> dict[str, Any] | None:
    raw = str(text).strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.removeprefix("json").strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = _first_json_object(raw)
        if data is None:
            return None
    return data if isinstance(data, dict) else None


def _first_json_object(text: str) -> dict[str, Any] | None:
    """First complete {...} block, ignoring whatever the model appended afterwards."""
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            char = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
                continue
            if char == '"':
                in_string = True
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    try:
                        parsed = json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
                    return parsed if isinstance(parsed, dict) else None
        start = text.find("{", start + 1)
    return None


def _value_equal(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-9
    if isinstance(a, str) and isinstance(b, str):
        if NUMBER_RE.match(a.strip()) and NUMBER_RE.match(b.strip()):
            return abs(float(a) - float(b)) < 1e-9
        return _norm(a) == _norm(b)
    return a == b


def field_accuracy(
    preds: Sequence[str], refs: Sequence[dict[str, Any]], keys: Sequence[str]
) -> dict[str, Any]:
    hits = dict.fromkeys(keys, 0)
    parsed = 0
    record_hits = 0
    for pred, ref in zip(preds, refs, strict=True):
        data = parse_json_answer(pred)
        if data is None:
            continue
        parsed += 1
        all_ok = True
        for key in keys:
            if key in data and key in ref and _value_equal(data[key], ref[key]):
                hits[key] += 1
            else:
                all_ok = False
        record_hits += int(all_ok)
    n = max(1, len(refs))
    return {
        "per_key": {k: hits[k] / n for k in keys},
        "exact_record": record_hits / n,
        "parsed": parsed,
        "n": len(refs),
    }


def exact_match_rate(preds: Sequence[str], refs: Sequence[str]) -> float:
    if not preds:
        return 0.0
    hits = sum(1 for p, r in zip(preds, refs, strict=True) if _norm(p) == _norm(r))
    return hits / len(preds)


def record_scores(preds: Sequence[str], refs: Sequence[dict[str, Any]], keys: Sequence[str]) -> list[float]:
    """1.0 per example when every requested field matches, 0.0 otherwise."""
    scores: list[float] = []
    for pred, ref in zip(preds, refs, strict=True):
        data = parse_json_answer(pred)
        ok = data is not None and all(
            key in data and key in ref and _value_equal(data[key], ref[key]) for key in keys
        )
        scores.append(1.0 if ok else 0.0)
    return scores


def paired_bootstrap(
    scores_a: Sequence[float], scores_b: Sequence[float], n: int = 2000, seed: int = 0
) -> dict[str, Any]:
    """Mean difference a - b with a percentile bootstrap CI (paired resampling)."""
    if len(scores_a) != len(scores_b):
        raise ValueError(f"score lists must have the same length, got {len(scores_a)} and {len(scores_b)}")
    if not scores_a:
        raise ValueError("no scores")
    diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b, strict=True)]
    mean = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        sample = [diffs[rng.randrange(len(diffs))] for _ in range(len(diffs))]
        means.append(sum(sample) / len(sample))
    means.sort()
    lo = means[int(0.025 * len(means))]
    hi = means[min(len(means) - 1, int(0.975 * len(means)))]
    return {
        "mean_diff": mean,
        "ci_low": lo,
        "ci_high": hi,
        "n": len(diffs),
        "significant": lo > 0 or hi < 0,
    }


@dataclass
class EvalReport:
    model: str
    adapter: str | None
    n: int
    holdout_loss: float | None = None
    field: dict[str, Any] = dc_field(default_factory=dict)
    exact_match: float | None = None
    comparison: dict[str, Any] = dc_field(default_factory=dict)
    details: list[dict[str, Any]] = dc_field(default_factory=list)
    judge: dict[str, Any] = dc_field(default_factory=dict)

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2, ensure_ascii=False), encoding="utf-8")
        return p

    def summary(self) -> str:
        lines = [
            f"model: {self.model}",
            f"adapter: {self.adapter or '-'}",
            f"examples: {self.n}",
        ]
        if self.holdout_loss is not None:
            lines.append(f"holdout loss: {self.holdout_loss:.4f}")
        if self.exact_match is not None:
            lines.append(f"exact match: {self.exact_match:.1%}")
        if self.field:
            for key, value in self.field.get("per_key", {}).items():
                lines.append(f"field {key}: {value:.1%}")
            record = self.field.get("exact_record", 0)
            lines.append(f"exact record: {record:.1%} (parsed {self.field.get('parsed')}/{self.n})")
        if self.comparison:
            c = self.comparison
            lines.append(
                f"tuned vs base: {c['mean_diff']:+.3f} "
                f"[{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] n={c['n']} "
                f"{'significant' if c.get('significant') else 'not significant'}"
            )
        if self.judge:
            lines.append(f"judge: {self.judge}")
        return "\n".join(lines)


def references_from(examples: Sequence[dict[str, Any]]) -> list[str]:
    out = []
    for ex in examples:
        msgs = ex.get("messages")
        out.append(str(msgs[-1]["content"]) if msgs else str(ex.get("answer") or ex.get("completion", "")))
    return out


def prompts_from(examples: Sequence[dict[str, Any]]) -> list[str]:
    out = []
    for ex in examples:
        msgs = ex.get("messages")
        if msgs:
            out.append(str(msgs[-2]["content"]) if len(msgs) > 1 else "")
        else:
            out.append(str(ex.get("question") or ex.get("prompt", "")))
    return out


def run_eval(
    model_dir: str,
    data_path: str,
    adapter: str | None = None,
    keys: Sequence[str] | None = None,
    limit: int | None = None,
    session_factory: Any = None,
) -> EvalReport:
    """Base vs. tuned on a held-out file, with exact match, per-field accuracy and a CI."""
    from tuner.data import load_jsonl

    examples = load_jsonl(data_path)
    if limit:
        examples = examples[:limit]
    prompts = prompts_from(examples)
    refs = references_from(examples)

    if session_factory is None:
        from tuner.chat import ChatSession as session_factory  # type: ignore[assignment]

    base = session_factory(model_dir)
    base_out = [base.ask(p) for p in prompts]
    del base

    tuned = session_factory(model_dir, adapter=adapter) if adapter else None
    tuned_out = [tuned.ask(p) for p in prompts] if tuned else base_out

    match_tuned = exact_match_rate(tuned_out, refs)
    match_base = exact_match_rate(base_out, refs)
    report = EvalReport(
        model=model_dir,
        adapter=adapter,
        n=len(examples),
        exact_match=match_tuned,
        details=[
            {"prompt": p, "reference": r, "base": b, "tuned": t}
            for p, r, b, t in zip(prompts, refs, base_out, tuned_out, strict=True)
        ],
    )
    refs_json: list[dict[str, Any]] = []
    if keys:
        refs_json = [parse_json_answer(r) or {} for r in refs]
        report.field = {
            "base": field_accuracy(base_out, refs_json, keys),
            "tuned": field_accuracy(tuned_out, refs_json, keys),
            "field_accuracy": field_accuracy(tuned_out, refs_json, keys)["per_key"],
            "exact_record": field_accuracy(tuned_out, refs_json, keys)["exact_record"],
            "parsed": field_accuracy(tuned_out, refs_json, keys)["parsed"],
            "n": len(examples),
        }
    if keys:
        refs_json = [parse_json_answer(r) or {} for r in refs]
        pair_tuned = record_scores(tuned_out, refs_json, keys)
        pair_base = record_scores(base_out, refs_json, keys)
    else:
        pair_tuned = [1.0 if _norm(t) == _norm(r) else 0.0 for t, r in zip(tuned_out, refs, strict=True)]
        pair_base = [1.0 if _norm(b) == _norm(r) else 0.0 for b, r in zip(base_out, refs, strict=True)]
    report.comparison = paired_bootstrap(pair_tuned, pair_base)
    report.comparison["exact_match_base"] = match_base
    return report


def holdout_loss(
    model_dir: str,
    data_path: str,
    adapter: str | None = None,
    seq_len: int = 512,
    limit: int | None = None,
    batch: int = 1,
) -> dict[str, Any]:
    """Masked cross-entropy on held-out completion data: the honest metric for style corpora.

    Exact match is meaningless for legal prose; perplexity on unseen text is not.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from tuner.data import collate, encode_examples, load_jsonl
    from tuner.train import masked_cross_entropy

    rows = load_jsonl(data_path)
    if limit:
        rows = rows[:limit]
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
    encoded = [
        {k: v[:seq_len] for k, v in item.items()}
        for item in encode_examples(rows, fmt="completion", chat_template=None, encode=encode)
    ]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model: Any = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16 if device == "cuda" else torch.float32, low_cpu_mem_usage=True
    ).to(device)
    if adapter:
        from tuner.export import AdapterMeta
        from tuner.profile import detect

        AdapterMeta.ensure_compatible(adapter, detect(model_dir).base_hash)
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    pad = tokenizer.pad_token_id or tokenizer.eos_token_id or 0
    total, tokens = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(encoded), batch):
            chunk = encoded[start : start + batch]
            tensors = {k: v.to(device) for k, v in collate(chunk, pad).items()}
            logits = model(**tensors).logits[:, :-1, :]
            labels = tensors["labels"][:, 1:]
            n = int((labels != -100).sum())
            if n == 0:
                continue
            total += float(masked_cross_entropy(logits, labels).detach()) * n
            tokens += n
    if tokens == 0:
        raise ValueError("held-out set produced no answer tokens; wrong --fmt or empty data")
    mean = total / tokens
    return {
        "loss": mean,
        "perplexity": math.exp(min(20.0, mean)),
        "tokens": tokens,
        "examples": len(encoded),
        "seq_len": seq_len,
    }
