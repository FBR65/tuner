from hypothesis import given, settings
from hypothesis import strategies as st

from tuner.data import (
    collate,
    encode_examples,
    make_renderer,
    validate,
)

TEMPLATE = (
    "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"
    "{% if add_generation_prompt %}<|assistant|>{% endif %}"
)

EXAMPLES = [
    {
        "messages": [
            {"role": "user", "content": "Who are you?"},
            {"role": "assistant", "content": "Ho ho ho!"},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "Where do you live?"},
            {"role": "assistant", "content": "North Pole."},
        ]
    },
]


def fake_encode(text: str) -> list[int]:
    return [ord(c) % 97 + 3 for c in text]


def test_chat_render_masks_prompt_only():
    enc = encode_examples(EXAMPLES, fmt="chat", chat_template=TEMPLATE, encode=fake_encode)
    assert len(enc) == 2
    item = enc[0]
    assert len(item["input_ids"]) == len(item["labels"])
    n_masked = sum(1 for x in item["labels"] if x == -100)
    n_loss = sum(1 for x in item["labels"] if x != -100)
    assert n_masked > 0 and n_loss > 0
    answer = item["input_ids"][n_masked:]
    assert answer == fake_encode("Ho ho ho!")


def test_zero_answer_tokens_blocks():
    ex = [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": ""}]}]
    rep = validate(ex, fmt="chat", chat_template=TEMPLATE, encode=fake_encode)
    assert rep.blocked
    assert any(i.code == "answer_empty" for i in rep.issues)


def test_duplicate_detection():
    rep = validate(EXAMPLES + [EXAMPLES[0]], fmt="chat", chat_template=TEMPLATE, encode=fake_encode)
    assert any(i.code == "duplicate" for i in rep.issues)
    assert any(i.severity == "warning" for i in rep.issues)


def test_leakage_between_splits():
    rep = validate(
        EXAMPLES,
        fmt="chat",
        chat_template=TEMPLATE,
        encode=fake_encode,
        eval_examples=[EXAMPLES[1]],
    )
    assert any(i.code == "leakage" for i in rep.issues)


def test_template_inconsistency_blocks():
    ex = [
        {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]},
        {
            "messages": [
                {"role": "system", "content": "x"},
                {"role": "user", "content": "c"},
                {"role": "assistant", "content": "d"},
            ]
        },
    ]
    rep = validate(ex, fmt="chat", chat_template=TEMPLATE, encode=fake_encode)
    assert any(i.code == "template_inconsistent" for i in rep.issues)


def test_token_collapse_warning():
    ex = [
        {"question": "q1", "answer": "Rs.1 debited"},
        {"question": "q2", "answer": "Rs.1debited"},
    ]
    rep = validate(ex, fmt="qa", chat_template=None, encode=fake_encode)
    assert any(i.code == "token_collapse" for i in rep.issues)


def test_length_stats_present():
    rep = validate(EXAMPLES, fmt="chat", chat_template=TEMPLATE, encode=fake_encode)
    assert rep.stats["p50"] > 0 and rep.stats["max"] >= rep.stats["p50"]
    assert rep.n_examples == 2


def test_completion_format_forces_no_chat_template():
    ex = [{"prompt": "Who are you?", "completion": "Ho ho ho!"}]
    rep = validate(ex, fmt="chat", chat_template=None, encode=fake_encode)
    assert any(i.code == "template_missing" for i in rep.issues)


@given(st.lists(st.integers(min_value=1, max_value=200), min_size=1, max_size=8))
@settings(max_examples=50, deadline=None)
def test_collate_pads_to_batch_max_not_global(lengths):
    samples = [{"input_ids": [1] * n, "labels": [-100] + [1] * (n - 1)} for n in lengths]
    batch = collate(samples, pad_token_id=0)
    assert batch["input_ids"].shape[-1] == max(lengths)
    assert batch["attention_mask"].shape == batch["input_ids"].shape
    for row in batch["attention_mask"].tolist():
        assert sum(row) == row.index(0) if 0 in row else True
    assert batch["labels"].shape == batch["input_ids"].shape


def test_renderer_returns_prompt_and_answer_split():
    render = make_renderer(TEMPLATE)
    prompt, answer = render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}])
    assert prompt.endswith("<|assistant|>")
    assert answer == "yo"
    assert "<|user|>hi" in prompt


def test_renderer_disables_thinking_when_template_supports_it():
    tpl = (
        "{% if enable_thinking %}<|think|>{% endif %}"
        "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    render = make_renderer(tpl)
    prompt, answer = render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}])
    assert "<|think|>" not in prompt
    assert prompt.endswith("<|assistant|>") and answer == "yo"


def test_template_helpers_like_transformers_are_available():
    """Granite's template calls strftime_now(); without it rendering dies."""
    tpl = (
        "{% set today = strftime_now('%B %d, %Y') %}[{{ today }}]"
        "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"
        "{% if add_generation_prompt %}<|assistant|>{% endif %}"
    )
    prompt, answer = make_renderer(tpl)(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
    )
    assert prompt.startswith("[") and prompt.endswith("<|assistant|>")
    assert "{%" not in prompt and answer == "yo"
