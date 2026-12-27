import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from tuner.distill import (
    Teacher,
    TeacherConfig,
    build_dataset,
    estimate_cost,
    judge,
)


class Handler(BaseHTTPRequestHandler):
    calls = 0
    fail_first = 0
    counter = {"n": 0}

    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("content-length", 0))
        body = json.loads(self.rfile.read(n))
        Handler.calls += 1
        if Handler.fail_first > 0:
            Handler.fail_first -= 1
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b'{"error":"boom"}')
            return
        user = body["messages"][-1]["content"]
        Handler.counter["n"] += 1
        answer = f"answer-{Handler.counter['n']}"
        if "JUDGE" in user:
            answer = '{"score": 4, "reason": "ok"}'
        if "BROKEN" in user:
            answer = "not json at all"
        payload = {"choices": [{"message": {"role": "assistant", "content": answer}}]}
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture()
def server(monkeypatch):
    Handler.calls = 0
    Handler.fail_first = 0
    Handler.counter = {"n": 0}
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    monkeypatch.setenv("TUNER_TEACHER_API_KEY", "sk-secret-123")
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def cfg(base, **kw):
    return TeacherConfig(
        base_url=base,
        model="test-teacher",
        temperature=0.0,
        max_tokens=64,
        max_cost_usd=5.0,
        price_in_per_mtok=1.0,
        price_out_per_mtok=2.0,
        **kw,
    )


def test_api_teacher_has_no_logit_mode(server):
    from tuner.distill import LOGIT_SUPPORTED

    assert LOGIT_SUPPORTED is False


def test_missing_key_fails_before_request(server, monkeypatch):
    monkeypatch.delenv("TUNER_TEACHER_API_KEY")
    t = Teacher(cfg(server))
    with pytest.raises(RuntimeError, match="TUNER_TEACHER_API_KEY"):
        t.complete("Who are you?")
    assert Handler.calls == 0


def test_retry_then_success(server):
    Handler.fail_first = 2
    t = Teacher(cfg(server), max_retries=3)
    assert t.complete("Who are you?").startswith("answer-")
    assert Handler.calls == 3


def test_gives_up_with_clear_error(server):
    Handler.fail_first = 99
    t = Teacher(cfg(server), max_retries=2)
    with pytest.raises(RuntimeError, match="2"):
        t.complete("Who are you?")


def test_cache_prevents_second_call(server, tmp_path):
    t = Teacher(cfg(server), cache_path=tmp_path / "cache.jsonl")
    a = t.complete("Who are you?")
    b = t.complete("Who are you?")
    assert a == b
    assert Handler.calls == 1
    assert t.stats.cache_hits == 1


def test_config_without_max_cost_is_rejected():
    with pytest.raises(ValueError, match="max_cost"):
        TeacherConfig(base_url="http://x", model="m", max_cost_usd=None)


def test_cost_estimate_counts_in_and_out():
    prompts = ["a" * 400, "b" * 400]
    cost = estimate_cost(prompts, cfg("http://x"), max_tokens=100)
    assert cost > 0


def test_build_dataset_reports_gaps_instead_of_filling(server, tmp_path):
    prompts = ["Who are you?", "Where do you live?"]
    out = tmp_path / "teacher.jsonl"
    report = build_dataset(prompts, Teacher(cfg(server)), out)
    assert report["written"] == 2
    assert report["failed"] == 0
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert all("teacher" in r for r in lines)
    assert report["usage"]["requests"] == 2


def test_build_dataset_counts_failures(server, tmp_path):
    Handler.fail_first = 99
    report = build_dataset(
        ["p1"], Teacher(cfg(server), max_retries=1, cache_path=tmp_path / "c.jsonl"), tmp_path / "o.jsonl"
    )
    assert report["failed"] == 1 and report["written"] == 0


def test_judge_parses_scores(server):
    rows = [{"prompt": "JUDGE this", "answer": "a"}, {"prompt": "JUDGE that", "answer": "b"}]
    rep = judge(rows, Teacher(cfg(server)))
    assert rep["scores"] == [4, 4]
    assert len(rep["details"]) == 2


def test_judge_fails_loudly_on_unparseable(server):
    rows = [{"prompt": "BROKEN", "answer": "a"}]
    with pytest.raises(ValueError, match="nicht parsebar|unparseable|JSON"):
        judge(rows, Teacher(cfg(server)))


def test_key_never_appears_in_run_files(server, tmp_path):
    run = tmp_path / "runs"
    t = Teacher(cfg(server), cache_path=run / "cache.jsonl")
    build_dataset(["Who are you?"], t, run / "out.jsonl")
    blob = "".join(p.read_text() for p in run.rglob("*") if p.is_file())
    assert "sk-secret-123" not in blob


def test_local_endpoint_without_key(server, monkeypatch):
    monkeypatch.delenv("TUNER_TEACHER_API_KEY", raising=False)
    cfg_local = TeacherConfig(base_url=server, model="m", max_cost_usd=1.0, requires_key=False)
    assert Teacher(cfg_local).complete("Who are you?").startswith("answer-")


def test_judge_tolerates_prose_after_the_json(server):
    from tuner.distill import judge_grounded

    class Chatty(Teacher):
        def complete(self, prompt):
            payload = {"score": 4, "reason": "belegt"}
            return "```json\n" + json.dumps(payload) + "\n```\n\nProsa danach."

    assert judge_grounded("q", "a", "quelle", Chatty(cfg(server)))["score"] == 4
