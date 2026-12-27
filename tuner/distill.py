"""Teacher-model distillation through an OpenAI-compatible endpoint.

Two hard rules from the spec:
- an API teacher has no logits, so token-level (logit) distillation is rejected up front;
- nothing is filled in silently: failed generations are counted and reported.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LOGIT_SUPPORTED = False
KEY_ENV = "TUNER_TEACHER_API_KEY"
JUDGE_SCHEMA_HINT = '{"score": <0-5>, "reason": "<short German sentence>"}'


@dataclass(frozen=True)
class TeacherConfig:
    base_url: str
    model: str
    max_cost_usd: float | None = None
    temperature: float = 0.0
    max_tokens: int = 512
    price_in_per_mtok: float = 0.0
    price_out_per_mtok: float = 0.0
    timeout_s: float = 120.0
    requires_key: bool = True

    def __post_init__(self) -> None:
        if self.max_cost_usd is None:
            raise ValueError("max_cost_usd is required: no API run without a spending limit (--max-cost).")
        if not self.base_url:
            raise ValueError("base_url is required")


@dataclass
class Usage:
    requests: int = 0
    cache_hits: int = 0
    failures: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "requests": self.requests,
            "cache_hits": self.cache_hits,
            "failures": self.failures,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


@dataclass
class Teacher:
    cfg: TeacherConfig
    cache_path: Path | None = None
    max_retries: int = 3
    retry_base_s: float = 0.05
    stats: Usage = field(default_factory=Usage)
    _cache: dict[str, str] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.cache_path is not None:
            self.cache_path = Path(self.cache_path)
            if self.cache_path.exists():
                for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        row = json.loads(line)
                        self._cache[row["key"]] = row["answer"]

    def _key(self, prompt: str) -> str:
        blob = f"{self.cfg.model}|{self.cfg.temperature}|{self.cfg.max_tokens}|{prompt}"
        return hashlib.sha256(blob.encode()).hexdigest()

    def _api_key(self) -> str:
        if not self.cfg.requires_key:
            # local llama.cpp / llama-swap endpoints usually accept any bearer token
            return "local"
        key = os.environ.get(KEY_ENV)
        if not key:
            raise RuntimeError(
                f"{KEY_ENV} is not set. Refusing to start before spending money or leaking nothing: "
                "export the key in the environment, it is never written to logs or run files."
            )
        return key

    def _url(self) -> str:
        base = self.cfg.base_url.rstrip("/")
        if base.endswith("/v1"):
            return base + "/chat/completions"
        if "/v1/" in base:
            return base
        return base + "/v1/chat/completions"

    def complete(self, prompt: str) -> str:
        key = self._key(prompt)
        if key in self._cache:
            self.stats.cache_hits += 1
            return self._cache[key]
        api_key = self._api_key()
        payload = {
            "model": self.cfg.model,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        body = json.dumps(payload).encode()
        last_error: str | None = None
        for attempt in range(1, self.max_retries + 1):
            req = urllib.request.Request(
                self._url(),
                data=body,
                headers={"content-type": "application/json", "authorization": f"Bearer {api_key}"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
                    data = json.loads(resp.read())
                self.stats.requests += 1
                usage = data.get("usage") or {}
                self.stats.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
                self.stats.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
                answer = str(data["choices"][0]["message"]["content"]).strip()
                if not answer:
                    raise ValueError("teacher returned an empty answer")
                self._remember(key, answer)
                return answer
            except (urllib.error.HTTPError, urllib.error.URLError, KeyError, ValueError, OSError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    time.sleep(self.retry_base_s * (2 ** (attempt - 1)))
        self.stats.failures += 1
        raise RuntimeError(
            f"teacher request failed nach {self.max_retries} Versuchen ({last_error}). "
            "The example stays a gap; it is not filled with an empty answer."
        )

    def _remember(self, key: str, answer: str) -> None:
        self._cache[key] = answer
        if self.cache_path is None:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"key": key, "answer": answer}, ensure_ascii=False) + "\n")


def estimate_cost(prompts: Sequence[str], cfg: TeacherConfig, max_tokens: int | None = None) -> float:
    """Rough but explicit: ~4 chars per token in, max_tokens out."""
    out_tokens = max_tokens if max_tokens is not None else cfg.max_tokens
    in_tokens = sum(max(1, len(p) // 4) for p in prompts)
    return in_tokens / 1e6 * cfg.price_in_per_mtok + out_tokens * len(prompts) / 1e6 * cfg.price_out_per_mtok


def check_budget(prompts: Sequence[str], teacher: Teacher) -> float:
    cost = estimate_cost(prompts, teacher.cfg)
    if teacher.cfg.max_cost_usd is not None and cost > teacher.cfg.max_cost_usd:
        raise ValueError(
            f"estimated teacher cost ${cost:.4f} exceeds --max-cost ${teacher.cfg.max_cost_usd:.4f}; "
            "reduce the dataset, max_tokens, or raise the limit explicitly."
        )
    return cost


def build_dataset(prompts: Sequence[str], teacher: Teacher, out_path: str | Path) -> dict[str, Any]:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    failed = 0
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    with out.open("w", encoding="utf-8") as fh:
        for prompt in prompts:
            try:
                answer = teacher.complete(prompt)
            except RuntimeError:
                failed += 1
                continue
            row = {
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": answer},
                ],
                "teacher": {"model": teacher.cfg.model, "at": stamp},
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    return {
        "written": written,
        "failed": failed,
        "requested": len(prompts),
        "path": str(out),
        "usage": teacher.stats.as_dict(),
    }


JUDGE_PROMPT = (
    "JUDGE. Bewerte die Antwort des Schuelers auf die Frage. Antworte NUR mit JSON, "
    "exakt in diesem Schema: " + JUDGE_SCHEMA_HINT + "\n\nFrage:\n<<<PROMPT>>>\n\nAntwort:\n<<<ANSWER>>>"
)


def judge(rows: Sequence[dict[str, Any]], teacher: Teacher) -> dict[str, Any]:
    scores: list[int] = []
    details: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        prompt = JUDGE_PROMPT.replace("<<<PROMPT>>>", str(row["prompt"])).replace(
            "<<<ANSWER>>>", str(row["answer"])
        )
        raw = teacher.complete(prompt)
        parsed = _parse_judgement(raw, i)
        scores.append(parsed["score"])
        details.append({**parsed, "prompt": row["prompt"]})
    if not scores:
        raise ValueError("judge got no rows; refusing to report an empty evaluation as success")
    return {
        "scores": scores,
        "mean": sum(scores) / len(scores),
        "details": details,
        "usage": teacher.stats.as_dict(),
    }


GROUNDED_PROMPT = (
    "JUDGE. Bewerte ausschliesslich die ANTWORT auf die FRAGE, anhand der QUELLE. "
    "Die Quelle ist Referenz, nicht Bewertungsgegenstand. "
    "5 = kurz, korrekt, vollstaendig durch die Quelle belegt. 3 = korrekt, aber unscharf. "
    "1 = falsch oder nicht belegt. 0 = keine Antwort. "
    "Wenn die Antwort nicht direkt auf die Frage eingeht (Gedankengang, Wiederholung, Abschweifung, "
    "oder sie nennt die Quelle statt zu antworten), hoechstens 2. "
    'Antworte NUR mit JSON: {"score": <0-5>, "reason": "<kurz, deutsch>"}\\n\\n'
    "QUELLE:\\n<<<SOURCE>>>\\n\\nFRAGE:\\n<<<Q>>>\\n\\nANTWORT:\\n<<<A>>>"
)


def judge_grounded(question: str, answer: str, source: str, teacher: Any) -> dict[str, Any]:
    """Judge with the source text in view: without it, correct answers get scored down."""
    prompt = (
        GROUNDED_PROMPT.replace("<<<SOURCE>>>", source)
        .replace("<<<Q>>>", question)
        .replace("<<<A>>>", answer)
    )
    return _parse_judgement(teacher.complete(prompt), 0)


def _parse_judgement(raw: str, index: int) -> dict[str, Any]:
    from tuner.evaluate import parse_json_answer

    data = parse_json_answer(raw)
    if data is None:
        raise ValueError(
            f"teacher judgement {index} ist nicht parsebar als JSON: {raw[:120]!r}. "
            "A failed judgement is an error, not a zero."
        )
    score = data.get("score")
    if not isinstance(score, int) or not 0 <= score <= 5:
        raise ValueError(f"teacher judgement {index} has invalid score {score!r} (expected 0..5)")
    return {"score": score, "reason": str(data.get("reason", ""))}
