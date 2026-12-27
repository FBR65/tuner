"""End-to-end trainer path on a tiny locally-built model: preflight, loop, adapter save."""

import json
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.integration


def build_tiny_model(dst: Path) -> Path:
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    cfg = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg)
    dst.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(dst)
    tok.save_pretrained(dst)
    (dst / "tokenizer_config.json").write_text(
        json.dumps(
            {
                **json.loads((dst / "tokenizer_config.json").read_text()),
                "chat_template": "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"
                "{% if add_generation_prompt %}<|assistant|>{% endif %}",
            }
        )
    )
    return dst


def test_trainer_runs_and_saves_adapter(tmp_path: Path):
    model_dir = build_tiny_model(tmp_path / "tiny")
    data = tmp_path / "d.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "content": "Wer bist du?"},
                {"role": "assistant", "content": "Hohoho!"},
            ]
        }
        for _ in range(3)
    ]
    data.write_text("\n".join(json.dumps(r) for r in rows))

    from tuner.train import TrainConfig, Trainer

    events = []
    cfg = TrainConfig(
        model_dir=str(model_dir),
        data_path=str(data),
        out_dir=str(tmp_path / "run"),
        steps=2,
        batch=1,
        seq_len=64,
        lr=1e-3,
    )
    trainer = Trainer(cfg, emit=events.append)
    pre = trainer.preflight()
    assert pre["plan"]["strategy"] in {"single", "single_qlora", "ddp_qlora"}
    result = trainer.run()
    assert result.steps == 2
    assert len(events) == 2 and events[0]["step"] == 0
    assert result.adapter_dir and (Path(result.adapter_dir) / "adapter_config.json").exists()
    assert (Path(result.adapter_dir) / "tuner_adapter.json").exists()


def test_preflight_blocks_bad_dataset(tmp_path: Path):
    model_dir = build_tiny_model(tmp_path / "tiny2")
    data = tmp_path / "bad.jsonl"
    data.write_text(
        json.dumps({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": ""}]})
    )
    from tuner.train import TrainConfig, Trainer

    trainer = Trainer(
        TrainConfig(
            model_dir=str(model_dir), data_path=str(data), out_dir=str(tmp_path / "run2"), steps=1, seq_len=64
        )
    )
    with pytest.raises(ValueError, match="blocked|answer"):
        trainer.preflight()


def test_moe_training_targets_experts_when_asked(tmp_path: Path):
    """Real transformers MoE code path: tiny Mixtral, experts as nn.Linear."""
    from transformers import AutoTokenizer, MixtralConfig, MixtralForCausalLM

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    cfg = MixtralConfig(
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_local_experts=4,
        num_experts_per_tok=2,
        max_position_embeddings=128,
    )
    model_dir = tmp_path / "tiny-moe"
    torch.manual_seed(0)
    MixtralForCausalLM(cfg).save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    tc = json.loads((model_dir / "tokenizer_config.json").read_text())
    template = "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}"
    (model_dir / "tokenizer_config.json").write_text(json.dumps({**tc, "chat_template": template}))

    from tuner.profile import detect

    shared = detect(model_dir)
    assert shared.is_moe and shared.moe_experts == 4
    assert not any("experts." in t for t in shared.lora_targets)

    all_experts = detect(model_dir, moe_strategy="all_experts")
    assert all_experts.fused_expert_params, "fused experts must be detected as parameters"
    assert "target_parameters" in all_experts.moe_note

    data = tmp_path / "moe.jsonl"
    data.write_text(
        json.dumps(
            {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hallo"}]}
        )
    )

    from tuner.train import TrainConfig, Trainer

    events = []
    trainer = Trainer(
        TrainConfig(
            model_dir=str(model_dir),
            data_path=str(data),
            out_dir=str(tmp_path / "moerun"),
            steps=2,
            batch=1,
            seq_len=32,
            moe_targets_experts=True,
        ),
        emit=events.append,
    )
    pre = trainer.preflight()
    assert pre["profile"]["moe_strategy"] == "all_experts"
    result = trainer.run()
    assert result.steps == 2 and len(events) == 2
    saved = json.loads((Path(result.adapter_dir) / "adapter_config.json").read_text())
    assert saved["target_parameters"], "the run must actually adapt the fused expert tensors"
    assert any("experts" in p for p in saved["target_parameters"])
