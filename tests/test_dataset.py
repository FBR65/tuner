import json

import pytest

from tuner.dataset import (
    DatasetReport,
    augment,
    chunk_text,
    from_csv,
    from_docs,
    from_logs,
    near_duplicate,
    split_dataset,
)


class FakeTeacher:
    """Deterministic stand-in for the API teacher: no network, no cost."""

    def __init__(self, fail_judge=False):
        self.calls = 0
        self.fail_judge = fail_judge
        self.stats = type("S", (), {"as_dict": lambda self: {"requests": 0, "cache_hits": 0}})()

    def complete(self, prompt: str) -> str:
        self.calls += 1
        if "JUDGE" in prompt:
            if self.fail_judge:
                return "kein json"
            score = 5 if "antwort:" in prompt.lower() else 2
            return json.dumps({"score": score, "reason": "ok"})
        if "Frage generieren" in prompt:
            return json.dumps(
                {
                    "items": [
                        {"question": "Was steht im Text?", "answer": "Der Nordpol ist kalt und hell."},
                        {"question": "Unbelegt?", "answer": "Voellig anderer Inhalt ohne Bezug."},
                    ]
                }
            )
        if "Variante" in prompt:
            return json.dumps({"question": "Wie kalt ist es am Nordpol?"})
        return "Antwort"


DOC = "Der Nordpol ist kalt und hell. Dort wohnen Wichtel. " * 40


def test_chunk_text_respects_size_and_overlap():
    chunks = chunk_text(DOC, size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 220 for c in chunks)
    assert chunks[0][-20:] in chunks[1] or chunks[0][-10:] in chunks[1]


def test_from_docs_drops_ungrounded_and_filters_by_judge(tmp_path):
    doc = tmp_path / "doc.txt"
    doc.write_text(DOC)
    out = tmp_path / "docs.jsonl"
    rep = from_docs([doc], FakeTeacher(), out, judge_threshold=3, questions_per_chunk=2, max_cost_usd=1.0)
    assert isinstance(rep, DatasetReport)
    assert rep.written >= 1
    assert rep.reasons.get("ungrounded", 0) >= 1
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert all(row["messages"][-1]["content"] for row in rows)
    assert all("source" in row for row in rows)


def test_from_docs_without_max_cost_is_refused(tmp_path):
    doc = tmp_path / "d.txt"
    doc.write_text(DOC)
    with pytest.raises(ValueError, match="max_cost"):
        from_docs([doc], FakeTeacher(), tmp_path / "o.jsonl", max_cost_usd=None)


def test_from_csv_builds_json_targets(tmp_path):
    csv = tmp_path / "sms.csv"
    csv.write_text("betrag,kategorie,haendler\n12.50,Essen,ALDI\n9,Transport,BVG\n")
    out = tmp_path / "sms.jsonl"
    rep = from_csv(
        csv, "Extrahiere: {betrag} {kategorie} {haendler}", ["betrag", "kategorie", "haendler"], out
    )
    assert rep.written == 2
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    target = json.loads(rows[0]["messages"][-1]["content"])
    assert target["betrag"] == 12.5 and target["haendler"] == "ALDI"


def test_from_csv_skips_empty_targets(tmp_path):
    csv = tmp_path / "x.csv"
    csv.write_text("betrag,kategorie\n12.5,Essen\n,Sonstiges\n")
    rep = from_csv(csv, "{betrag}", ["betrag", "kategorie"], tmp_path / "o.jsonl")
    assert rep.written == 1 and rep.reasons.get("empty_target") == 1


def test_from_logs_normalizes_roles(tmp_path):
    logs = tmp_path / "logs.jsonl"
    logs.write_text(
        "\n".join(
            [
                json.dumps(
                    {"messages": [{"role": "human", "content": "hi"}, {"role": "gpt", "content": "hallo"}]}
                ),
                json.dumps(
                    {
                        "conversation": [
                            {"from": "user", "value": "servus"},
                            {"from": "assistant", "value": "gruezi"},
                        ]
                    }
                ),
                json.dumps({"role": "", "content": "kaputt"}),
            ]
        )
    )
    rep = from_logs(logs, tmp_path / "o.jsonl")
    assert rep.written == 2
    rows = [json.loads(x) for x in (tmp_path / "o.jsonl").read_text().splitlines()]
    assert [m["role"] for m in rows[0]["messages"]] == ["user", "assistant"]
    assert rep.reasons.get("malformed") == 1


def test_augment_keeps_answer_and_filters_low_scores(tmp_path):
    src = tmp_path / "src.jsonl"
    src.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "Wer bist du?"},
                    {"role": "assistant", "content": "Hohoho!"},
                ]
            }
        )
    )
    rep = augment(src, FakeTeacher(), tmp_path / "aug.jsonl", variants=2, judge_threshold=4, max_cost_usd=1.0)
    rows = [json.loads(x) for x in (tmp_path / "aug.jsonl").read_text().splitlines()]
    assert rep.written == len(rows)
    assert all(r["messages"][-1]["content"] == "Hohoho!" for r in rows)


def test_judge_unparseable_aborts_when_systematic(tmp_path):
    """Spec: unparseable judgements are errors, not zeroes - >20 % means the teacher drifts."""
    src = tmp_path / "src.jsonl"
    src.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ho"}]})
    )
    with pytest.raises(ValueError, match="unparseable"):
        augment(src, FakeTeacher(fail_judge=True), tmp_path / "a.jsonl", variants=1, max_cost_usd=1.0)


def test_single_unparseable_judgement_is_counted_then_aborts(tmp_path):
    src = tmp_path / "src.jsonl"
    src.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ho"}]})
        + "\n"
        + json.dumps(
            {"messages": [{"role": "user", "content": "anders"}, {"role": "assistant", "content": "anders"}]}
        )
    )

    class Flaky(FakeTeacher):
        def __init__(self):
            super().__init__()
            self.seen = 0

        def complete(self, prompt):
            if "JUDGE" in prompt:
                self.seen += 1
                if self.seen == 1:
                    return "kein json"
            return super().complete(prompt)

    with pytest.raises(ValueError, match="unparseable"):
        augment(src, Flaky(), tmp_path / "a.jsonl", variants=1, max_cost_usd=1.0)


def test_near_duplicate_detects_paraphrase():
    assert near_duplicate("Der Nordpol ist kalt und hell", "Der Nordpol ist kalt und hell.")
    assert not near_duplicate("Der Nordpol ist kalt", "Berlin ist eine grosse Stadt")


def test_split_is_deterministic_and_leakage_free(tmp_path):
    src = tmp_path / "all.jsonl"
    rows = [
        {"messages": [{"role": "user", "content": f"frage {i}"}, {"role": "assistant", "content": "antwort"}]}
        for i in range(20)
    ]
    src.write_text("\n".join(json.dumps(r) for r in rows))
    train, ev = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    r1 = split_dataset(src, train, ev, eval_ratio=0.25)
    r2 = split_dataset(src, tmp_path / "t2.jsonl", tmp_path / "e2.jsonl", eval_ratio=0.25)
    assert r1 == r2
    assert r1["eval"] + r1["train"] == 20
    assert 3 <= r1["eval"] <= 7
    users = [json.loads(x)["messages"][0]["content"] for x in ev.read_text().splitlines()]
    train_users = {json.loads(x)["messages"][0]["content"] for x in train.read_text().splitlines()}
    assert not (set(users) & train_users)


def test_from_docs_max_chunks_limits_cost(tmp_path):
    big = tmp_path / "big.txt"
    big.write_text("\n\n".join(["Der Nordpol ist kalt und hell." * 8] * 20))
    out = tmp_path / "o.jsonl"
    t = FakeTeacher()
    from_docs([big], t, out, max_cost_usd=1.0, chunk_size=200, max_chunks=2)
    assert t.calls <= 2 * 3  # 2 chunks, each: 1 generation + up to 2 judgements


def test_document_judge_sees_the_source(tmp_path):
    """A judge without the source scores correct answers down (found with the real teacher)."""
    seen = []

    class Recording(FakeTeacher):
        def complete(self, prompt):
            seen.append(prompt)
            return super().complete(prompt)

    doc = tmp_path / "d.txt"
    doc.write_text(DOC)
    from_docs([doc], Recording(), tmp_path / "o.jsonl", max_cost_usd=1.0, max_chunks=1)
    judge_prompts = [p for p in seen if "JUDGE" in p]
    assert judge_prompts and all("Quelle" in p for p in judge_prompts)
