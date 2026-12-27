#!/usr/bin/env python3
"""Build a German legal-language corpus from the federal legal information API.

Standalone on purpose: no `tuner` import, no model, no GPU, no extra dependencies
(stdlib only). The output is `prompt`/`completion` JSONL, which `tuner` can validate and
train on directly (`tuner validate --fmt completion`, `tuner train --data ...`).

Source: https://testphase.rechtsinformationen.bund.de/v1 (trial service, no API key).
License: the trial service has not established reuse terms yet (expected 2028); the manifest
records that instead of inventing a license.

Usage:
    python tools/legal_dataset.py --out data/legal --decisions 50 --legislation 10
    python tools/legal_dataset.py --out data/legal --court BGH --date-from 2025-01-01 --no-cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

API_BASE = "https://testphase.rechtsinformationen.bund.de/v1"
USER_AGENT = "legal-language-dataset/0.1 (local research)"
LICENSE_NOTE = (
    "Testphase-API: Nutzungsbedingungen für die Daten sind noch nicht festgelegt (erwartet 2028). "
    "Kein Lizenzversprechen in diesem Manifest."
)

DECISION_FIELDS = (
    ("leitsatz", "Leitsatz"),
    ("tenor", "Tenor"),
    ("tatbestand", "Tatbestand"),
    ("entscheidungsgruende", "Entscheidungsgründe"),
    ("gruende", "Gründe"),
    ("abweichendeMeinung", "Abweichende Meinung"),
)
SKIP_TAGS = frozenset({"marker", "authorialNote", "note", "footnote"})
SENTENCE_END = re.compile(r"(?<=[.!?:;])\s+")
BLANK_LINES = re.compile(r"\n\s*\n+")


@dataclass(frozen=True)
class LegalSection:
    label: str
    text: str


@dataclass
class LegalReport:
    out: str
    decisions: int = 0
    legislation: int = 0
    rows: int = 0
    train: int = 0
    eval: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    documents: list[dict[str, Any]] = field(default_factory=list)

    def drop(self, reason: str) -> None:
        self.dropped[reason] = self.dropped.get(reason, 0) + 1

    def as_dict(self) -> dict[str, Any]:
        return {
            "out": self.out,
            "decisions": self.decisions,
            "legislation": self.legislation,
            "rows": self.rows,
            "train": self.train,
            "eval": self.eval,
            "dropped": self.dropped,
            "documents": len(self.documents),
        }


class LegalAPI:
    """Read-through HTTP cache with 429/5xx handling. Only stdlib."""

    def __init__(
        self,
        base_url: str = API_BASE,
        cache_dir: str | Path | None = None,
        timeout: float = 60.0,
        retries: int = 4,
        sleep: Callable[[float], None] = time.sleep,
        opener: Callable[..., Any] | None = None,
        min_interval: float = 0.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.timeout = timeout
        self.retries = retries
        self.sleep = sleep
        self.opener = opener
        self.min_interval = min_interval
        self._last_request = 0.0

    def url(self, path: str, params: dict[str, Any] | None = None) -> str:
        if path.startswith("http"):
            target = path
        elif path.startswith("/v1/"):
            origin = "{0.scheme}://{0.netloc}".format(urllib.parse.urlsplit(self.base_url))
            target = origin + path
        else:
            target = f"{self.base_url}/{path.lstrip('/')}"
        clean = {k: v for k, v in (params or {}).items() if v is not None}
        return f"{target}?{urllib.parse.urlencode(clean)}" if clean else target

    def get_bytes(self, path: str, **params: Any) -> bytes:
        url = self.url(path, params)
        cached = self._cache_path(url)
        if cached is not None and cached.exists():
            return cached.read_bytes()
        body = self._fetch(url)
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_suffix(".tmp")
            tmp.write_bytes(body)
            tmp.replace(cached)
        return body

    def get_json(self, path: str, **params: Any) -> Any:
        return json.loads(self.get_bytes(path, **params))

    def collection(
        self, path: str, params: dict[str, Any] | None = None, pages: int = 1, size: int = 100
    ) -> list[Any]:
        items: list[Any] = []
        for page in range(max(1, pages)):
            data = self.get_json(path, pageIndex=page, size=size, **(params or {}))
            members = data.get("member") or []
            for member in members:
                items.append(member.get("item", member) if isinstance(member, dict) else member)
            if not members or not (data.get("view") or {}).get("next"):
                break
        return items

    def _cache_path(self, url: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / f"{hashlib.sha256(url.encode()).hexdigest()}.bin"

    def _fetch(self, url: str) -> bytes:
        last_error: Exception | None = None
        delay = 0.0
        for attempt in range(self.retries + 1):
            self._throttle()
            request = urllib.request.Request(
                url,
                headers={"User-Agent": USER_AGENT, "Accept": "application/json, application/xml;q=0.9, */*"},
            )
            try:
                opener = self.opener or urllib.request.urlopen
                with opener(request, timeout=self.timeout) as response:
                    return bytes(response.read())
            except urllib.error.HTTPError as exc:
                if exc.code == 429:
                    delay = _retry_after(exc, default=1.0)
                elif 500 <= exc.code < 600:
                    delay = min(60.0, 2.0**attempt)
                else:
                    raise
                last_error = exc
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                last_error = exc
                delay = min(60.0, 2.0**attempt)
            if attempt < self.retries:
                self.sleep(delay)
        raise RuntimeError(f"request failed after {self.retries + 1} attempts: {url} ({last_error})")

    def _throttle(self) -> None:
        if self.min_interval <= 0:
            return
        wait = self.min_interval - (time.monotonic() - self._last_request)
        if wait > 0:
            self.sleep(wait)
        self._last_request = time.monotonic()


def _retry_after(exc: urllib.error.HTTPError, default: float) -> float:
    try:
        return max(0.0, float(exc.headers.get("Retry-After", default)))
    except (TypeError, ValueError):
        return default


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _inline(elem: ET.Element) -> str:
    if _local(elem.tag) in SKIP_TAGS:
        return ""
    text = elem.text or ""
    for child in elem:
        text += _inline(child) + (child.tail or "")
    return text


def _block(elem: ET.Element) -> str:
    """Collect text and put list numbers / paragraphs on their own lines."""
    if _local(elem.tag) in SKIP_TAGS:
        return ""
    text = elem.text or ""
    for child in elem:
        name = _local(child.tag)
        piece = _block(child)
        tail = child.tail or ""
        if name == "num":
            text += f"{piece.strip()} "
        elif name in {"p", "heading"}:
            text += f"{piece.strip()}\n{tail}"
        else:
            text += piece + tail
    return text


def legislation_articles(xml: bytes | str) -> list[LegalSection]:
    """One section per `article` element: label from num+heading, body without the label."""
    root = ET.fromstring(xml)
    sections: list[LegalSection] = []
    for article in root.iter():
        if _local(article.tag) != "article":
            continue
        num = heading = ""
        for child in article:
            name = _local(child.tag)
            if name == "num":
                num = _inline(child).strip()
            elif name == "heading":
                heading = _inline(child).strip()
        body = "\n\n".join(
            part
            for child in article
            if _local(child.tag) not in {"num", "heading"}
            for part in [_clean(_block(child))]
            if part
        )
        label = " ".join(p for p in (num, heading) if p)
        if body:
            sections.append(LegalSection(label=label or "Text", text=body))
    return sections


def decision_sections(doc: dict[str, Any]) -> list[LegalSection]:
    sections = []
    for key, label in DECISION_FIELDS:
        text = doc.get(key)
        if isinstance(text, str) and text.strip():
            sections.append(LegalSection(label=label, text=_clean(text)))
    return sections


def _clean(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def pack_chunks(text: str, size: int = 1200) -> list[str]:
    """Sentence-aware chunks, each at most `size` characters, no overlap, no loss."""
    if size < 1:
        raise ValueError("size must be positive")
    paragraphs = [p.strip() for p in BLANK_LINES.split(_clean(text)) if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if len(paragraph) > size:
            if current:
                chunks.append(current)
                current = ""
            chunks.extend(_split_long(paragraph, size))
            continue
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) <= size:
            current = candidate
            continue
        if current:
            chunks.append(current)
        current = paragraph
    if current:
        chunks.append(current)
    return chunks


def _split_long(paragraph: str, size: int) -> list[str]:
    """Split one over-long paragraph on sentence boundaries, then on word boundaries."""
    pieces: list[str] = []
    for sentence in (s.strip() for s in SENTENCE_END.split(paragraph)):
        if not sentence:
            continue
        while len(sentence) > size:
            cut = sentence.rfind(" ", 0, size)
            if cut < size // 2:
                cut = size
            pieces.append(sentence[:cut].strip())
            sentence = sentence[cut:].lstrip()
        if sentence:
            pieces.append(sentence)
    merged: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}".strip()
        if len(candidate) <= size:
            current = candidate
        else:
            if current:
                merged.append(current)
            current = piece
    if current:
        merged.append(current)
    return merged


def _norm_key(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip().lower()).encode()).hexdigest()


def _decision_header(doc: dict[str, Any]) -> str:
    court = str(doc.get("gericht") or doc.get("courtName") or "Gericht")
    kind = str(doc.get("dokumenttyp") or "Entscheidung")
    day = str(doc.get("datum") or "")
    number = str(doc.get("aktenzeichen") or doc.get("dokumentNummer") or "")
    return f"{court}, {kind} vom {day} – {number}".strip()


def _legislation_header(name: str, abbreviation: str) -> str:
    return f"{name} ({abbreviation})" if abbreviation else name


def build_legal_dataset(
    out: str | Path,
    *,
    decisions: int = 25,
    legislation: int = 5,
    court: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    search_term: str | None = None,
    chunk_size: int = 1200,
    min_chars: int = 160,
    eval_ratio: float = 0.15,
    base_url: str = API_BASE,
    cache_dir: str | Path | None = ".cache/legal",
    api: Any | None = None,
    retrieved_at: str | None = None,
) -> LegalReport:
    """Fetch, extract and write the corpus. `api` is injectable for offline tests."""
    if not 0 <= eval_ratio < 1:
        raise ValueError("eval_ratio must be in [0, 1)")
    api = api or LegalAPI(base_url, cache_dir=cache_dir, min_interval=0.1)
    retrieved_at = retrieved_at or datetime.now(UTC).isoformat(timespec="seconds")
    out_dir = Path(out)
    report = LegalReport(out=str(out_dir))
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()

    def add_rows(
        header: str, section: LegalSection, source: dict[str, Any], provenance: dict[str, Any]
    ) -> None:
        for chunk in pack_chunks(section.text, chunk_size):
            if len(chunk) < min_chars:
                report.drop("too_short")
                continue
            key = _norm_key(chunk)
            if key in seen:
                report.drop("duplicate")
                continue
            seen.add(key)
            rows.append(
                {
                    "prompt": f"{header}\n{section.label}\n\n",
                    "completion": chunk,
                    "source": {**source, "section": section.label},
                    "provenance": {**provenance, "retrieved_at": retrieved_at},
                }
            )

    if decisions > 0:
        params = {
            "sort": "-date",
            "court": court,
            "dateFrom": date_from,
            "dateTo": date_to,
            "searchTerm": search_term,
        }
        found = api.collection("/rechtsprechung", params, pages=math.ceil(decisions / 100))
        for item in found[:decisions]:
            number = item.get("documentNumber") or str(item.get("@id", "")).rsplit("/", 1)[-1]
            path = f"/rechtsprechung/{number}"
            try:
                doc = api.get_json(path)
            except Exception:  # noqa: BLE001 - one broken document must not kill the corpus
                report.drop("fetch_error")
                continue
            sections = decision_sections(doc)
            if not sections:
                report.drop("no_text")
                continue
            report.decisions += 1
            url = f"{base_url.rstrip('/')}/rechtsprechung/{number}"
            header = _decision_header(doc)
            source = {"type": "rechtsprechung", "id": number, "ecli": doc.get("ecli"), "url": url}
            report.documents.append({"type": "rechtsprechung", "id": number, "url": url, "title": header})
            for section in sections:
                add_rows(header, section, source, {"generator": "legal_dataset.py", "api": base_url})

    if legislation > 0:
        params = {
            "mostRelevantOn": date_to or datetime.now(UTC).date().isoformat(),
            "searchTerm": search_term,
        }
        found = api.collection("/legislation", params, pages=math.ceil(legislation / 100))
        for item in found[:legislation]:
            eli = item.get("legislationIdentifier") or str(item.get("@id", "")).split("/legislation/", 1)[-1]
            encodings = item.get("encoding") or []
            if not any(e.get("encodingFormat") == "application/xml" for e in encodings):
                try:
                    encodings = api.get_json(f"/legislation/{eli}").get("encoding") or []
                except Exception:  # noqa: BLE001
                    encodings = []
            xml_url = next(
                (
                    e.get("contentUrl")
                    for e in encodings
                    if e.get("encodingFormat") == "application/xml" and e.get("contentUrl")
                ),
                None,
            )
            if not xml_url:
                report.drop("no_xml")
                continue
            try:
                articles = legislation_articles(api.get_bytes(xml_url))
            except Exception:  # noqa: BLE001
                report.drop("fetch_error")
                continue
            if not articles:
                report.drop("no_text")
                continue
            report.legislation += 1
            name = str(item.get("name") or eli)
            abbreviation = str(item.get("abbreviation") or "")
            header = _legislation_header(name, abbreviation)
            url = f"{base_url.rstrip('/')}/legislation/{eli}"
            source = {"type": "legislation", "id": eli, "url": url}
            report.documents.append({"type": "legislation", "id": eli, "url": url, "title": header})
            for section in articles:
                add_rows(header, section, source, {"generator": "legal_dataset.py", "api": base_url})

    ordered = sorted(rows, key=lambda row: _norm_key(row["completion"]))
    n_eval = max(1, math.floor(len(ordered) * eval_ratio)) if len(ordered) > 1 and eval_ratio > 0 else 0
    eval_rows, train_rows = ordered[:n_eval], ordered[n_eval:]
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {"corpus.jsonl": ordered, "train.jsonl": train_rows, "eval.jsonl": eval_rows}
    written: dict[str, dict[str, Any]] = {}
    for name, subset in files.items():
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in subset)
        (out_dir / name).write_text(payload, encoding="utf-8")
        written[name] = {"rows": len(subset), "sha256": hashlib.sha256(payload.encode()).hexdigest()}
    report.rows = len(ordered)
    report.train = len(train_rows)
    report.eval = len(eval_rows)

    manifest = {
        "kind": "legal-language-corpus",
        "created_at": retrieved_at,
        "api": base_url,
        "format": "completion",
        "why_completion": (
            "prompt/completion works for any decoder model (also base models without a chat "
            "template); a chat format would bake in a model-specific template"
        ),
        "filters": {
            "decisions": decisions,
            "legislation": legislation,
            "court": court,
            "date_from": date_from,
            "date_to": date_to,
            "search_term": search_term,
            "chunk_size": chunk_size,
            "min_chars": min_chars,
            "eval_ratio": eval_ratio,
        },
        "counts": {
            "documents": len(report.documents),
            "decisions": report.decisions,
            "legislation": report.legislation,
            "rows": report.rows,
            "train": report.train,
            "eval": report.eval,
            "dropped": report.dropped,
        },
        "documents": report.documents,
        "files": written,
        "license": LICENSE_NOTE,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--decisions", type=int, default=25, help="number of court decisions (0 = skip)")
    p.add_argument("--legislation", type=int, default=5, help="number of laws (0 = skip)")
    p.add_argument("--court", help="court filter, e.g. BGH, BVerfG")
    p.add_argument("--date-from", help="decision date >= YYYY-MM-DD")
    p.add_argument("--date-to", help="decision date <= YYYY-MM-DD (also mostRelevantOn for laws)")
    p.add_argument("--search-term", help="keyword filter (applies to both sources)")
    p.add_argument("--chunk-size", type=int, default=1200, help="max characters per completion")
    p.add_argument("--min-chars", type=int, default=160, help="drop chunks shorter than this")
    p.add_argument("--eval-ratio", type=float, default=0.15)
    p.add_argument("--base-url", default=API_BASE)
    p.add_argument("--cache-dir", default=".cache/legal")
    p.add_argument("--no-cache", action="store_true", help="do not read or write the response cache")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_legal_dataset(
        args.out,
        decisions=args.decisions,
        legislation=args.legislation,
        court=args.court,
        date_from=args.date_from,
        date_to=args.date_to,
        search_term=args.search_term,
        chunk_size=args.chunk_size,
        min_chars=args.min_chars,
        eval_ratio=args.eval_ratio,
        base_url=args.base_url,
        cache_dir=None if args.no_cache else args.cache_dir,
    )
    print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    return 0 if report.rows else 1


if __name__ == "__main__":
    sys.exit(main())
