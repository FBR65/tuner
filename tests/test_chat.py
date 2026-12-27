from tuner.chat import build_messages, render_prompt


class FakeTok:
    chat_template = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "".join(f"<|{m['role']}|>{m['content']}" for m in messages) + "<|assistant|>"


class NoTemplateTok:
    chat_template = None


def test_render_uses_model_template_and_generation_prompt():
    out = render_prompt(FakeTok(), "Wer bist du?")
    assert out == "<|user|>Wer bist du?<|assistant|>"


def test_render_never_invents_a_template():
    assert render_prompt(NoTemplateTok(), "Wer bist du?") == "Wer bist du?"


def test_system_turn_is_first():
    msgs = build_messages("frage", system="du bist knapp")
    assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "user"
