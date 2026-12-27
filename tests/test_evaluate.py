import json

from tuner.evaluate import (
    exact_match_rate,
    field_accuracy,
    paired_bootstrap,
    parse_json_answer,
)


def test_parse_json_answer_tolerates_fences_and_prose():
    assert parse_json_answer('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_answer('Hier: {"a": 2}') == {"a": 2}
    assert parse_json_answer("kein json") is None


def test_field_accuracy_counts_only_requested_keys():
    preds = [
        '{"betrag": 12.5, "kategorie": "Essen"}',
        '{"betrag": 9, "kategorie": "Essen"}',
        "kein json",
        '{"kategorie": "Essen"}',
    ]
    refs = [
        {"betrag": 12.5, "kategorie": "Essen"},
        {"betrag": 9, "kategorie": "Essen"},
        {"betrag": 1, "kategorie": "Essen"},
        {"betrag": 3, "kategorie": "Essen"},
    ]
    res = field_accuracy(preds, refs, keys=["betrag", "kategorie"])
    assert res["per_key"]["betrag"] == 0.5
    assert res["per_key"]["kategorie"] == 0.75
    assert res["exact_record"] == 0.5
    assert res["parsed"] == 3


def test_field_accuracy_normalises_numbers_and_case():
    res = field_accuracy(
        ['{"betrag": 12.50, "name": "ALDI"}'], [{"betrag": 12.5, "name": "aldi"}], keys=["betrag", "name"]
    )
    assert res["per_key"]["betrag"] == 1.0 and res["per_key"]["name"] == 1.0


def test_exact_match_ignores_whitespace_and_case():
    assert exact_match_rate(["Hohoho!  Na klar."], ["hohoho! na klar."]) == 1.0
    assert exact_match_rate(["a"], ["b"]) == 0.0


def test_paired_bootstrap_is_deterministic_and_reports_ci():
    scores_a = [1, 0, 1, 1, 0, 1, 1, 1]
    scores_b = [0, 0, 1, 0, 0, 1, 0, 1]
    r1 = paired_bootstrap(scores_a, scores_b, n=500, seed=3)
    r2 = paired_bootstrap(scores_a, scores_b, n=500, seed=3)
    assert r1 == r2
    assert r1["mean_diff"] > 0
    assert r1["ci_low"] <= r1["mean_diff"] <= r1["ci_high"]
    assert r1["n"] == 8


def test_paired_bootstrap_identical_gives_zero_difference():
    r = paired_bootstrap([1, 0], [1, 0], n=200, seed=1)
    assert r["mean_diff"] == 0.0 and r["ci_low"] <= 0 <= r["ci_high"]


def test_paired_bootstrap_needs_same_length():
    import pytest

    with pytest.raises(ValueError, match="length"):
        paired_bootstrap([1, 0], [1], n=10, seed=1)


def test_report_writes_json(tmp_path):
    from tuner.evaluate import EvalReport

    rep = EvalReport(
        model="m",
        adapter=None,
        n=2,
        holdout_loss=1.25,
        field={"field_accuracy": {"betrag": 0.5, "exact_record": 0.5, "parsed": 2, "n": 2}},
        exact_match=0.5,
        comparison={"mean_diff": 0.1, "ci_low": 0.0, "ci_high": 0.2, "n": 2},
        details=[{"prompt": "p", "base": "a", "tuned": "b"}],
    )
    path = rep.write(tmp_path / "eval.json")
    assert json.loads(path.read_text())["holdout_loss"] == 1.25


class FakeSession:
    """Stands in for ChatSession so the eval wiring is testable without loading a model."""

    answers: dict[str, str] = {}
    tuned_answers: dict[str, str] = {}

    def __init__(self, model_dir, adapter=None, **kw):
        self.adapter = adapter

    def ask(self, prompt, **kw):
        return (self.tuned_answers if self.adapter else self.answers).get(prompt, "unbekannt")


def test_run_eval_wires_base_and_tuned_without_loading_models(tmp_path):
    from tuner.evaluate import run_eval

    data = tmp_path / "e.jsonl"
    data.write_text(
        "\n".join(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "frage1"},
                        {"role": "assistant", "content": '{"betrag": 10}'},
                    ]
                },
                ensure_ascii=False,
            )
            for _ in range(3)
        )
    )
    FakeSession.answers = {"frage1": "keine ahnung"}
    FakeSession.tuned_answers = {"frage1": '{"betrag": 10}'}
    rep = run_eval("m", str(data), adapter="adapter", keys=["betrag"], session_factory=FakeSession)
    assert rep.n == 3
    assert rep.exact_match == 1.0
    assert rep.field["exact_record"] == 1.0
    assert rep.comparison["mean_diff"] == 1.0


def test_parse_json_answer_takes_first_object_when_model_repeats():
    raw = '{"betrag": 52.49, "haendler": "Lidl"}"  {"betrag": 52.49, "haendler": "Lidl"}'
    assert parse_json_answer(raw) == {"betrag": 52.49, "haendler": "Lidl"}


def test_parse_json_answer_handles_nested_and_escaped_braces():
    raw = r'prefix {"a": {"b": "}"}, "c": "x\"y"} suffix {"d": 1}'
    assert parse_json_answer(raw) == {"a": {"b": "}"}, "c": 'x"y'}
