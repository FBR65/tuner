import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tuner.gguf_eval import (
    ExportComparison,
    LlamaCppCompleter,
    compare_paths,
    render_prompts,
    write_report,
)


def rows():
    return [
        {"messages": [{"role": "user", "content": "frage 1"}, {"role": "assistant", "content": '{"a": 1}'}]},
        {"messages": [{"role": "user", "content": "frage 2"}, {"role": "assistant", "content": '{"a": 2}'}]},
    ]


def test_compare_reports_delta_and_warns_without_raising():
    prompts = ["p1", "p2"]
    refs = ['{"a": 1}', '{"a": 2}']
    good = lambda p: '{"a": 1}' if p == "p1" else '{"a": 2}'  # noqa: E731
    report = compare_paths(
        prompts,
        refs,
        base=lambda p: "keine ahnung",
        adapter=good,
        gguf=lambda p: '{"a": 9}',
        keys=["a"],
        tolerance=0.02,
    )
    assert isinstance(report, ExportComparison)
    assert report.vs_adapter["mean_diff"] == -1.0
    assert report.passed is False
    assert report.notes and "Reported, not blocked" in report.notes[0]
    assert report.paths[1].field["exact_record"] == 1.0


def test_compare_passes_when_gguf_matches_adapter():
    report = compare_paths(
        ["p1"],
        ['{"a": 1}'],
        base=lambda p: "x",
        adapter=lambda p: '{"a": 1}',
        gguf=lambda p: '{"a": 1}',
        keys=["a"],
    )
    assert report.passed is True and not report.notes
    assert report.vs_adapter["mean_diff"] == 0.0


def test_compare_without_keys_uses_exact_match():
    report = compare_paths(
        ["p"], ["Hohoho!"], base=lambda p: "hi", adapter=lambda p: "Hohoho!", gguf=lambda p: "hohoho!"
    )
    assert report.paths[2].exact_match == 1.0
    assert report.passed is True


def test_render_prompts_uses_row_text_for_completion_data():
    out = render_prompts([{"prompt": "Sachverhalt: ", "completion": "x"}], tokenizer_dir="ignored")
    assert out == ["Sachverhalt: "]


def test_render_prompts_rejects_unknown_rows():
    with pytest.raises(ValueError, match="neither"):
        render_prompts([{"foo": 1}], tokenizer_dir="ignored")


def test_report_roundtrip(tmp_path):
    report = compare_paths(["p"], ["a"], base=lambda p: "a", adapter=lambda p: "a", gguf=lambda p: "a")
    path = write_report(report, tmp_path / "r.json")
    assert json.loads(path.read_text())["n"] == 1


class Handler(BaseHTTPRequestHandler):
    seen: list[dict] = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("content-length", 0))
        body = json.loads(self.rfile.read(n))
        Handler.seen.append(body)
        data = json.dumps({"content": " antwort"}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture()
def server():
    Handler.seen = []
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def test_llamacpp_completer_sends_raw_prompt_and_stops(server):
    c = LlamaCppCompleter(server, n_predict=32)
    assert c.complete("BGH, Urteil vom …") == "antwort"
    sent = Handler.seen[0]
    assert sent["prompt"] == "BGH, Urteil vom …"
    assert sent["temperature"] == 0.0
    assert "<|im_end|>" in sent["stop"]
    assert c.calls == 1


def test_llamacpp_completer_reports_transport_errors():
    c = LlamaCppCompleter("http://127.0.0.1:1", timeout_s=0.5)
    with pytest.raises(RuntimeError, match="failed"):
        c.complete("x")


def test_compare_accepts_precomputed_answers():
    report = compare_paths(
        ["p1", "p2"],
        ['{"a": 1}', '{"a": 2}'],
        base=["x", "y"],
        adapter=['{"a": 1}', '{"a": 2}'],
        gguf=['{"a": 1}', '{"a": 2}'],
        keys=["a"],
    )
    assert report.passed is True


def test_compare_rejects_wrong_precomputed_length():
    with pytest.raises(ValueError, match="prompt count"):
        compare_paths(["p1"], ["a"], base=["x"], adapter=["a"], gguf=[])


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("http://h:1", "http://h:1/completion"),
        ("http://h:1/completion", "http://h:1/completion"),
        ("http://h:1/v1", "http://h:1/v1/completions"),
        ("http://h:1/v1/completions", "http://h:1/v1/completions"),
    ],
)
def test_completer_url_forms(base_url, expected):
    assert LlamaCppCompleter(base_url)._url() == expected


def test_completer_reads_openai_style_payload(monkeypatch):
    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"choices": [{"text": " aus openai"}]}).encode()

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Resp())
    assert LlamaCppCompleter("http://h:1/v1").complete("x") == "aus openai"
