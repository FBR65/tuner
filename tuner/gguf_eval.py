"""Evaluate the same model before and after GGUF export on the same held-out set.

Three paths, one prompt string per example, identical decoding settings:
base (Transformers) -> adapter (Transformers + PEFT) -> GGUF (llama.cpp HTTP).

The report never blocks an export: it states the delta and whether it stayed inside a tolerance.
Blocking on a small eval set would be false confidence; a number the user can read is honest.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from tuner.evaluate import (
    _norm,
    exact_match_rate,
    field_accuracy,
    paired_bootstrap,
    parse_json_answer,
    record_scores,
)


def render_prompts(rows: Sequence[dict[str, Any]], tokenizer_dir: str) -> list[str]:
    """One rendered string per row, produced once and reused by every backend."""
    prompts: list[str] = []
    chat = [r for r in rows if "messages" in r]
    if chat:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
        template = getattr(tokenizer, "chat_template", None)
        if not template:
            raise ValueError("chat data but the tokenizer has no chat template; cannot render prompts")
        for row in rows:
            messages = row["messages"][:-1] if row["messages"][-1]["role"] == "assistant" else row["messages"]
            rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            if not isinstance(rendered, str):
                raise ValueError("chat template returned tokens; expected text (tokenize=False)")
            prompts.append(rendered)
        return prompts
    for row in rows:
        if "prompt" in row:
            prompts.append(str(row["prompt"]))
        elif "question" in row:
            prompts.append(f"Q: {row['question']}\nA: ")
        else:
            raise ValueError("row has neither messages, prompt nor question")
    return prompts


def references(rows: Sequence[dict[str, Any]]) -> list[str]:
    out = []
    for row in rows:
        if "messages" in row:
            out.append(str(row["messages"][-1]["content"]))
        elif "completion" in row:
            out.append(str(row["completion"]))
        else:
            out.append(str(row.get("answer", "")))
    return out


@dataclass
class PathResult:
    name: str
    answers: list[str]
    exact_match: float
    field: dict[str, Any] | None = None


@dataclass
class ExportComparison:
    n: int
    keys: list[str] | None
    paths: list[PathResult] = field(default_factory=list)
    vs_adapter: dict[str, Any] = field(default_factory=dict)
    vs_base: dict[str, Any] = field(default_factory=dict)
    tolerance: float = 0.02
    passed: bool = True
    notes: list[str] = field(default_factory=list)
    details: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        lines = [f"examples: {self.n}"]
        for p in self.paths:
            line = f"{p.name:8s} exact match {p.exact_match:.1%}"
            if p.field:
                line += f" · exact record {p.field['exact_record']:.1%} (parsed {p.field['parsed']}/{self.n})"
            lines.append(line)
        if self.vs_adapter:
            c = self.vs_adapter
            lines.append(
                f"GGUF vs adapter: {c['mean_diff']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}] "
                f"{'significant' if c.get('significant') else 'not significant'}"
            )
        if self.vs_base:
            c = self.vs_base
            lines.append(f"adapter vs base: {c['mean_diff']:+.3f} [{c['ci_low']:+.3f}, {c['ci_high']:+.3f}]")
        lines.append(
            f"gate: {'inside' if self.passed else 'WARNING'} tolerance {self.tolerance:+.3f} (report only)"
        )
        return "\n".join(lines)


class LlamaCppCompleter:
    """Talks to llama.cpp / llama-swap over the raw completion endpoint (no re-templating)."""

    def __init__(
        self,
        base_url: str,
        n_predict: int = 128,
        timeout_s: float = 180.0,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.n_predict = n_predict
        self.timeout_s = timeout_s
        self.model = model
        self.api_key = api_key
        self.calls = 0

    def _url(self) -> str:
        """llama-swap exposes /completion (native) and /v1/completions (OpenAI); both take a raw prompt."""
        if self.base_url.endswith(("/completion", "/completions")):
            return self.base_url
        if self.base_url.endswith("/v1"):
            return self.base_url + "/completions"
        return self.base_url + "/completion"

    def complete(self, prompt: str) -> str:
        payload: dict[str, Any] = {
            "prompt": prompt,
            "n_predict": self.n_predict,
            "temperature": 0.0,
            "top_k": 1,
            "stop": ["<|im_end|>", "<|end_of_text|>", "<|eot_id|>"],
        }
        if self.model:
            payload["model"] = self.model
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self._url(), data=json.dumps(payload).encode(), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read())
        except (urllib.error.HTTPError, urllib.error.URLError, OSError) as exc:
            raise RuntimeError(f"llama.cpp endpoint {self._url()} failed: {exc}") from exc
        self.calls += 1
        if "content" in data:
            return str(data["content"]).strip()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"llama.cpp endpoint {self._url()} returned no choices: {str(data)[:200]}")
        return str(choices[0].get("text", "")).strip()


class HFCompleter:
    """Transformers path (optionally with a PEFT adapter), greedy like the server."""

    def __init__(self, model_dir: str, adapter: str | None = None, max_new_tokens: int = 128) -> None:
        self.model_dir = model_dir
        self.adapter = adapter
        self.max_new_tokens = max_new_tokens
        self._model: Any = None
        self._tokenizer: Any = None

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        model: Any = AutoModelForCausalLM.from_pretrained(
            self.model_dir,
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            low_cpu_mem_usage=True,
        )
        model = model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
        if self.adapter:
            from peft import PeftModel

            from tuner.export import AdapterMeta
            from tuner.profile import detect

            AdapterMeta.ensure_compatible(self.adapter, detect(self.model_dir).base_hash)
            model = PeftModel.from_pretrained(model, self.adapter).eval()
        self._model = model

    def complete(self, prompt: str) -> str:
        import torch

        if self._model is None:
            self._load()
        ids = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        stops = {self._tokenizer.eos_token_id}
        for token in ("<|im_end|>", "<|end_of_text|>", "<|eot_id|>"):
            tid = self._tokenizer.convert_tokens_to_ids(token)
            if isinstance(tid, int) and tid >= 0:
                stops.add(tid)
        with torch.no_grad():
            out = self._model.generate(
                **ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
                eos_token_id=sorted(i for i in stops if isinstance(i, int)),
            )
        return self._tokenizer.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    def release(self) -> None:
        self._model = None
        self._tokenizer = None
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # pragma: no cover
            pass


def _score(name: str, answers: list[str], refs: Sequence[str], keys: Sequence[str] | None) -> PathResult:
    exact = exact_match_rate(answers, refs)
    fieldresult = None
    if keys:
        refs_json = [parse_json_answer(r) or {} for r in refs]
        fieldresult = field_accuracy(answers, refs_json, keys)
        fieldresult["exact_record"] = fieldresult.get("exact_record", 0.0)
    return PathResult(name=name, answers=answers, exact_match=exact, field=fieldresult)


def _answers(source: Any, prompts: Sequence[str]) -> list[str]:
    """Either a callable (generated now) or a precomputed list (generated already, model released)."""
    if isinstance(source, (list, tuple)):
        if len(source) != len(prompts):
            raise ValueError("precomputed answers must match the prompt count")
        return [str(a) for a in source]
    return [str(source(p)) for p in prompts]


def compare_paths(
    prompts: Sequence[str],
    refs: Sequence[str],
    *,
    base: Any,
    adapter: Any,
    gguf: Any,
    keys: Sequence[str] | None = None,
    tolerance: float = 0.02,
) -> ExportComparison:
    """Run the same prompts through all three paths and compare them pairwise."""
    if not (len(prompts) == len(refs)):
        raise ValueError("prompts and references must have the same length")
    answers = {
        "base": _answers(base, prompts),
        "adapter": _answers(adapter, prompts),
        "gguf": _answers(gguf, prompts),
    }
    paths = [_score(name, answers[name], refs, keys) for name in ("base", "adapter", "gguf")]
    report = ExportComparison(
        n=len(prompts), keys=list(keys) if keys else None, paths=paths, tolerance=tolerance
    )
    refs_json = [parse_json_answer(r) or {} for r in refs]

    if keys:
        pair = {
            "adapter": record_scores(answers["adapter"], refs_json, keys),
            "gguf": record_scores(answers["gguf"], refs_json, keys),
            "base": record_scores(answers["base"], refs_json, keys),
        }
    else:
        pair = {
            name: [1.0 if _norm(a) == _norm(r) else 0.0 for a, r in zip(answers[name], refs, strict=True)]
            for name in answers
        }
    report.vs_adapter = paired_bootstrap(pair["gguf"], pair["adapter"])
    report.vs_base = paired_bootstrap(pair["adapter"], pair["base"])
    delta = report.vs_adapter["mean_diff"]
    report.passed = delta >= -abs(tolerance)
    if not report.passed:
        report.notes.append(
            f"GGUF scored {delta:+.3f} below the adapter (tolerance -{abs(tolerance):.3f}). "
            "Reported, not blocked: check quantization level and stop tokens before shipping."
        )
    report.details = [
        {
            "prompt": p,
            "reference": r,
            "base": answers["base"][i],
            "adapter": answers["adapter"][i],
            "gguf": answers["gguf"][i],
        }
        for i, (p, r) in enumerate(zip(prompts, refs, strict=True))
    ]
    return report


def write_report(report: ExportComparison, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report.as_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return p
