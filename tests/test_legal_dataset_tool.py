"""Standalone legal-dataset tool: offline fixtures, no network, no model, no GPU."""

import importlib.util
import json
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

MODULE = Path(__file__).resolve().parents[1] / "tools" / "legal_dataset.py"
_spec = importlib.util.spec_from_file_location("legal_dataset_tool", MODULE)
assert _spec and _spec.loader
legal = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = legal  # dataclasses resolve their module through sys.modules
_spec.loader.exec_module(legal)

LEG_XML = """<?xml version="1.0" encoding="UTF-8"?>
<akomaNtoso xmlns="http://rechtsinformationen.bund.de/schema/norm/0.1"><act><body>
<article eId="art-z1"><num>§ 1</num><heading>Anwendungsbereich</heading>
 <paragraph eId="art-z1_abs-z"><content>
  <p>Diese Verordnung gilt für <marker name="kw"/>Bioabfälle.</p>
  <blockList><item><num>1.</num><p>Erster Punkt.</p></item></blockList>
  <authorialNote><p>Fußnote weg.</p></authorialNote>
 </content></paragraph></article>
<article eId="art-z2"><num>§ 2</num><heading>Begriffe</heading>
 <paragraph><content><p>Zweiter Text.</p></content></paragraph></article>
</body></act></akomaNtoso>""".encode()

DECISION = {
    "dokumentNummer": "KORE1",
    "ecli": "ECLI:DE:BGH:2026:171226UIZR5.26.0",
    "gericht": "BGH",
    "dokumenttyp": "Urteil",
    "datum": "2026-12-17",
    "aktenzeichen": "I ZR 5/26",
    "leitsatz": "Ein Leitsatz zur Rechtsfrage.",
    "tenor": "",
    "tatbestand": "Der Kläger trägt vor.",
    "entscheidungsgruende": "Die Revision ist begründet.",
    "gruende": None,
}


def test_legislation_articles_extract_num_heading_and_text():
    articles = legal.legislation_articles(LEG_XML)

    assert [a.label for a in articles] == ["§ 1 Anwendungsbereich", "§ 2 Begriffe"]
    assert "Bioabfälle" in articles[0].text
    assert "1. Erster Punkt." in articles[0].text
    assert "Fuß" not in articles[0].text  # footnotes are not training text
    assert "§ 1" not in articles[0].text  # the label is not repeated in the body


def test_decision_sections_keep_order_and_skip_empty_fields():
    sections = legal.decision_sections(DECISION)

    assert [s.label for s in sections] == ["Leitsatz", "Tatbestand", "Entscheidungsgründe"]
    assert sections[0].text == "Ein Leitsatz zur Rechtsfrage."


@given(
    st.lists(st.sampled_from(["Satz eins.", "Satz zwei!", "Noch ein Satz?", "Wort"]), min_size=1, max_size=30)
)
def test_chunks_respect_size_and_lose_no_content(sentences):
    text = " ".join(sentences)

    chunks = legal.pack_chunks(text, 40)

    assert all(chunk for chunk in chunks)
    assert all(len(chunk) <= 40 for chunk in chunks), chunks
    assert "".join(chunks).replace(" ", "") == text.replace(" ", "")


def test_paragraph_packing_respects_size():
    text = "\n\n".join(["A" * 30, "B" * 30, "C" * 30])

    chunks = legal.pack_chunks(text, 80)

    assert all(len(chunk) <= 80 for chunk in chunks)
    assert len(chunks) == 2  # A+B fit, C does not


def test_chunks_split_long_unpunctuated_text():
    chunks = legal.pack_chunks("A" * 250, 100)

    assert all(len(c) <= 100 for c in chunks)
    assert "".join(chunks) == "A" * 250


class Response:
    def __init__(self, body):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_api_resolves_v1_paths_without_doubling_the_prefix():
    api = legal.LegalAPI()

    assert api.url("/v1/legislation/eli/x.xml") == (
        "https://testphase.rechtsinformationen.bund.de/v1/legislation/eli/x.xml"
    )
    assert api.url("/rechtsprechung/KORE1") == (
        "https://testphase.rechtsinformationen.bund.de/v1/rechtsprechung/KORE1"
    )


def test_api_retries_on_429_and_honours_retry_after(tmp_path):
    calls, sleeps = [], []

    def opener(req, timeout):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "rate", {"Retry-After": "0"}, None)
        return Response(b'{"ok": 1}')

    api = legal.LegalAPI(cache_dir=tmp_path, opener=opener, sleep=sleeps.append, retries=2)

    assert api.get_json("/v1/x") == {"ok": 1}
    assert len(calls) == 2
    assert sleeps == [0.0]


def test_api_reads_second_time_from_cache(tmp_path):
    calls = []

    def opener(req, timeout):
        calls.append(req.full_url)
        return Response(b'{"ok": 2}')

    first = legal.LegalAPI(cache_dir=tmp_path, opener=opener)
    assert first.get_json("/v1/y") == {"ok": 2}
    second = legal.LegalAPI(cache_dir=tmp_path, opener=lambda *a, **k: pytest.fail("network on cache hit"))
    assert second.get_json("/v1/y") == {"ok": 2}
    assert len(calls) == 1


class FakeAPI:
    def __init__(self):
        self.xml = LEG_XML
        self.docs = {
            "/rechtsprechung/KORE1": DECISION,
            "/rechtsprechung/KORE2": {
                **DECISION,
                "dokumentNummer": "KORE2",
                "tatbestand": DECISION["leitsatz"],
            },
        }
        self.legislation = {
            "eli/x": {
                "name": "Testverordnung",
                "abbreviation": "TestV",
                "legislationIdentifier": "eli/x",
                "encoding": [
                    {
                        "contentUrl": "/v1/legislation/eli/x/regelungstext-1.xml",
                        "encodingFormat": "application/xml",
                    }
                ],
            }
        }
        self.calls = []

    def collection(self, path, params=None, pages=1, size=100):
        self.calls.append((path, params, pages))
        if path == "/rechtsprechung":
            return [{"documentNumber": "KORE1"}, {"documentNumber": "KORE2"}]
        if path == "/legislation":
            return [{"legislationIdentifier": "eli/x"}]
        raise AssertionError(path)

    def get_json(self, path, **params):
        if path in self.docs:
            return self.docs[path]
        if path.startswith("/legislation/"):
            return self.legislation[path.split("/legislation/", 1)[1]]
        raise AssertionError(path)

    def get_bytes(self, path, **params):
        assert path.endswith(".xml")
        return self.xml


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_build_writes_completion_rows_split_and_manifest(tmp_path):
    report = legal.build_legal_dataset(
        tmp_path,
        decisions=2,
        legislation=1,
        chunk_size=400,
        min_chars=10,
        eval_ratio=0.25,
        api=FakeAPI(),
        retrieved_at="2026-12-27T00:00:00+00:00",
    )

    rows = read_jsonl(tmp_path / "corpus.jsonl")
    assert rows and report.rows == len(rows) == report.train + report.eval
    assert report.eval >= 1 and report.train >= 1
    for row in rows:
        assert set(row) == {"prompt", "completion", "source", "provenance"}
        assert row["prompt"].endswith("\n\n")
        assert row["completion"].strip()
        assert row["source"]["url"].startswith("https://testphase.rechtsinformationen.bund.de/v1/")
        assert row["provenance"]["generator"] == "legal_dataset.py"
    assert {r["source"]["type"] for r in rows} == {"rechtsprechung", "legislation"}

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["documents"] == 3
    assert manifest["filters"]["decisions"] == 2
    assert "Testphase" in manifest["license"]
    for name, info in manifest["files"].items():
        import hashlib

        digest = hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        assert info["sha256"] == digest
        assert info["rows"] == len(read_jsonl(tmp_path / name))


def test_build_is_deterministic_and_deduplicates(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    legal.build_legal_dataset(a, decisions=2, legislation=1, chunk_size=400, min_chars=10, api=FakeAPI())
    rep = legal.build_legal_dataset(
        b, decisions=2, legislation=1, chunk_size=400, min_chars=10, api=FakeAPI()
    )

    assert (a / "corpus.jsonl").read_bytes() == (b / "corpus.jsonl").read_bytes()
    assert rep.dropped.get("duplicate", 0) >= 1  # KORE2 repeats KORE1 text fields


def test_build_drops_short_fragments(tmp_path):
    report = legal.build_legal_dataset(tmp_path, decisions=2, legislation=1, min_chars=10_000, api=FakeAPI())

    assert report.rows == 0
    assert report.dropped.get("too_short", 0) > 0


def test_output_is_tuner_compatible_completion(tmp_path):
    legal.build_legal_dataset(
        tmp_path, decisions=2, legislation=1, chunk_size=400, min_chars=10, api=FakeAPI()
    )

    from tuner.data import detect_format, load_jsonl, validate

    rows = load_jsonl(tmp_path / "corpus.jsonl")
    assert detect_format(rows) == "completion"
    report = validate(rows, fmt="completion", chat_template=None, encode=lambda t: list(range(len(t))))
    assert not report.blocked, report.as_dict()


def test_tool_does_not_import_tuner_torch_or_transformers():
    code = (
        "import importlib.util, sys;"
        f"spec=importlib.util.spec_from_file_location('t', {str(MODULE)!r});"
        "m=importlib.util.module_from_spec(spec);sys.modules['t']=m;spec.loader.exec_module(m);"
        "assert 'tuner' not in sys.modules and 'torch' not in sys.modules "
        "and 'transformers' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert proc.returncode == 0, proc.stderr


def http_error(url, code, headers=None):
    return urllib.error.HTTPError(url, code, "boom", headers or {}, None)


def test_api_gives_up_after_retryable_errors(tmp_path):
    calls, sleeps = [], []

    def opener(req, timeout):
        calls.append(req.full_url)
        raise http_error(req.full_url, 503)

    api = legal.LegalAPI(cache_dir=None, opener=opener, sleep=sleeps.append, retries=1)

    with pytest.raises(RuntimeError, match="503"):
        api.get_json("/v1/z")
    assert len(calls) == 2
    assert len(sleeps) == 1


def test_api_does_not_retry_404(tmp_path):
    sleeps = []

    def opener(req, timeout):
        raise http_error(req.full_url, 404)

    api = legal.LegalAPI(cache_dir=tmp_path, opener=opener, sleep=sleeps.append, retries=3)

    with pytest.raises(urllib.error.HTTPError):
        api.get_json("/v1/z")
    assert sleeps == []


def test_api_retries_connection_errors(tmp_path):
    calls = []

    def opener(req, timeout):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise urllib.error.URLError("offline")
        return Response(b'{"ok": 3}')

    api = legal.LegalAPI(cache_dir=None, opener=opener, sleep=lambda _: None, retries=1)

    assert api.get_json("/v1/z") == {"ok": 3}
    assert len(calls) == 2


def test_retry_after_with_garbage_header_uses_default():
    exc = http_error("https://x", 429, {"Retry-After": "soon"})

    assert legal._retry_after(exc, default=2.0) == 2.0


def test_no_cache_means_no_cache_files(tmp_path):
    calls = []

    def opener(req, timeout):
        calls.append(req.full_url)
        return Response(b"{}")

    api = legal.LegalAPI(cache_dir=None, opener=opener)
    api.get_json("/v1/z")
    api.get_json("/v1/z")

    assert len(calls) == 2
    assert not list(tmp_path.iterdir())


def test_collection_pages_and_unwraps_items():
    pages = {
        0: {"member": [{"item": {"n": 1}}, {"n": 2}], "view": {"next": "/v1/x?pageIndex=1"}},
        1: {"member": [{"item": {"n": 3}}], "view": {"next": None}},
    }
    api = legal.LegalAPI(cache_dir=None)
    calls = []

    def fake_get_json(path, **params):
        calls.append(params)
        return pages[params["pageIndex"]]

    api.get_json = fake_get_json  # type: ignore[method-assign]

    assert api.collection("/x", {"q": "a"}, pages=5) == [{"n": 1}, {"n": 2}, {"n": 3}]
    assert [c["pageIndex"] for c in calls] == [0, 1]


def test_api_keeps_absolute_urls():
    assert legal.LegalAPI().url("https://example.org/a") == "https://example.org/a"


def test_main_writes_empty_dataset_and_returns_nonzero(tmp_path):
    code = legal.main(["--out", str(tmp_path), "--decisions", "0", "--legislation", "0", "--no-cache"])

    assert code == 1
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["counts"]["rows"] == 0


class BrokenAPI(FakeAPI):
    def __init__(self):
        super().__init__()
        self.fail = None

    def get_json(self, path, **params):
        if path == "/rechtsprechung/KORE1":
            raise RuntimeError("down")
        if path == "/rechtsprechung/KORE2":
            return {"dokumentNummer": "KORE2"}
        if self.fail == "bad-xml":
            raise AssertionError("unexpected")
        return super().get_json(path, **params)


def test_builder_counts_fetch_and_no_text_drops(tmp_path):
    report = legal.build_legal_dataset(tmp_path, decisions=2, legislation=0, api=BrokenAPI())

    assert report.decisions == 0
    assert report.dropped.get("fetch_error") == 1
    assert report.dropped.get("no_text") == 1


class BadXmlAPI(FakeAPI):
    def get_bytes(self, path, **params):
        return b"<not xml"


class NoXmlAPI(FakeAPI):
    def collection(self, path, params=None, pages=1, size=100):
        return [{"legislationIdentifier": "eli/none"}]

    def get_json(self, path, **params):
        return {"encoding": [{"contentUrl": "/v1/x.zip", "encodingFormat": "application/zip"}]}

    def get_bytes(self, path, **params):
        raise AssertionError("no xml to fetch")


def test_builder_counts_bad_xml_and_missing_encoding(tmp_path):
    bad = legal.build_legal_dataset(tmp_path / "bad", decisions=0, legislation=1, api=BadXmlAPI())
    none = legal.build_legal_dataset(tmp_path / "none", decisions=0, legislation=1, api=NoXmlAPI())

    assert bad.dropped.get("fetch_error") == 1
    assert none.dropped.get("no_xml") == 1


def test_builder_uses_xml_encoding_from_search_item(tmp_path):
    class DirectXmlAPI(FakeAPI):
        def collection(self, path, params=None, pages=1, size=100):
            return [
                {
                    "legislationIdentifier": "eli/x",
                    "name": "Testverordnung",
                    "abbreviation": "TestV",
                    "encoding": [{"contentUrl": "/v1/x.xml", "encodingFormat": "application/xml"}],
                }
            ]

    report = legal.build_legal_dataset(tmp_path, decisions=0, legislation=1, min_chars=10, api=DirectXmlAPI())

    assert report.legislation == 1
    assert report.rows > 0


def test_pack_chunks_rejects_nonpositive_size():
    with pytest.raises(ValueError, match="positive"):
        legal.pack_chunks("Text", 0)


def test_pack_chunks_flushes_before_a_long_paragraph():
    chunks = legal.pack_chunks("kurz\n\n" + "B" * 120, 60)

    assert chunks[0] == "kurz"
    assert all(len(chunk) <= 60 for chunk in chunks)


def test_split_long_packs_pieces_across_sentences():
    chunks = legal.pack_chunks("aaaa bbbb. cccc dddd.", 10)

    assert chunks == ["aaaa bbbb.", "cccc dddd."]


def test_legislation_header_without_abbreviation():
    assert legal._legislation_header("Nur Name", "") == "Nur Name"


class EmptyXmlAPI(FakeAPI):
    def get_bytes(self, path, **params):
        return b"<akomaNtoso><act><body/></act></akomaNtoso>"


class MissingEncodingAPI(FakeAPI):
    def collection(self, path, params=None, pages=1, size=100):
        return [{"legislationIdentifier": "eli/none"}]

    def get_json(self, path, **params):
        raise RuntimeError("metadata down")


def test_builder_handles_xml_without_articles_and_metadata_failure(tmp_path):
    empty = legal.build_legal_dataset(tmp_path / "empty", decisions=0, legislation=1, api=EmptyXmlAPI())
    missing = legal.build_legal_dataset(
        tmp_path / "missing", decisions=0, legislation=1, api=MissingEncodingAPI()
    )

    assert empty.dropped.get("no_text") == 1
    assert missing.dropped.get("no_xml") == 1


def test_throttle_waits_between_requests():
    sleeps = []
    api = legal.LegalAPI(min_interval=1.0, sleep=sleeps.append)
    api._last_request = legal.time.monotonic() + 10

    api._throttle()

    assert sleeps and sleeps[0] > 1
