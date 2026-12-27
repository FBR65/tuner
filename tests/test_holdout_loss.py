import json
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.integration


def _tiny_model(dst: Path) -> Path:
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    cfg = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(cfg).save_pretrained(dst)
    tok.save_pretrained(dst)
    return dst


def test_holdout_loss_is_finite_and_deterministic(tmp_path: Path):
    from tuner.evaluate import holdout_loss

    model_dir = _tiny_model(tmp_path / "m")
    data = tmp_path / "d.jsonl"
    data.write_text(
        "\n".join(
            json.dumps({"prompt": "Sachverhalt: ", "completion": "Der Antrag wird abgelehnt."})
            for _ in range(2)
        )
    )
    a = holdout_loss(str(model_dir), str(data), seq_len=32)
    b = holdout_loss(str(model_dir), str(data), seq_len=32)
    assert a["loss"] > 0 and a["perplexity"] > 1
    assert a["loss"] == b["loss"]
    assert a["tokens"] > 0


def test_holdout_loss_rejects_empty_answers(tmp_path: Path):
    from tuner.evaluate import holdout_loss

    model_dir = _tiny_model(tmp_path / "m2")
    data = tmp_path / "e.jsonl"
    data.write_text(json.dumps({"prompt": "x", "completion": ""}))
    with pytest.raises(ValueError, match="no answer tokens"):
        holdout_loss(str(model_dir), str(data), seq_len=32)
