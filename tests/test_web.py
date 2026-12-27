import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tuner.web import create_app


@pytest.fixture()
def client(tmp_path: Path):
    app = create_app(sandbox=tmp_path)
    return TestClient(app)


def test_index_page_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "Train" in r.text or "Lernen" in r.text


def test_validate_endpoint_reports_blocked_dataset(client):
    payload = {
        "examples": [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": ""}]}],
        "fmt": "chat",
        "chat_template": "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}",
        "encode": "char",
    }
    r = client.post("/api/validate", json=payload)
    assert r.status_code == 200
    body = r.json()
    assert body["blocked"] is True
    assert any(i["code"] == "answer_empty" for i in body["issues"])


def test_validate_rejects_unknown_format(client):
    r = client.post("/api/validate", json={"examples": [{}], "fmt": "xml", "encode": "char"})
    assert r.status_code == 400


def test_plan_endpoint_uses_per_rank_rule(client):
    r = client.post(
        "/api/plan",
        json={
            "params_b": 3.0,
            "trainable_m": 20,
            "seq_len": 4096,
            "hidden_size": 2048,
            "n_layers": 24,
            "gpus": [{"vram_gb": 8}, {"vram_gb": 8}],
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["strategy"] == "ddp_qlora"
    assert body["estimated_gb"] <= 8


def test_plan_endpoint_rejects_heterogeneous(client):
    r = client.post(
        "/api/plan",
        json={
            "params_b": 1.0,
            "trainable_m": 10,
            "seq_len": 1024,
            "hidden_size": 1024,
            "n_layers": 12,
            "gpus": [{"vram_gb": 8}, {"vram_gb": 24}],
        },
    )
    assert r.status_code == 400
    assert "homogen" in r.json()["detail"].lower()


def test_sse_stream_emits_events_in_order(client):
    run_id = client.post("/api/runs", json={"kind": "fake", "steps": 60}).json()["run_id"]
    events = []
    with client.stream("GET", f"/api/runs/{run_id}/events") as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
            if len(events) >= 60:
                break
    assert len(events) == 60
    assert [e["step"] for e in events] == list(range(60))
    assert all("loss" in e for e in events)


def test_unknown_run_is_404(client):
    assert client.get("/api/runs/nope/events").status_code == 404


def test_upload_then_validate_roundtrip(client, tmp_path: Path):
    ds = tmp_path / "d.jsonl"
    ds.write_text(
        "\n".join(
            json.dumps(
                {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ho"}]}
            )
            for _ in range(3)
        )
    )
    r = client.post(
        "/api/validate",
        json={
            "path": str(ds),
            "fmt": "chat",
            "chat_template": "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}",
            "encode": "char",
        },
    )
    assert r.status_code == 200
    assert r.json()["n_examples"] == 3
