import json
from pathlib import Path

import pytest

from tuner.profile import detect, estimate

QWEN_WEIGHTS = {
    "model.embed_tokens.weight": [151936, 1024],
    "model.layers.0.self_attn.q_proj.weight": [1024, 1024],
    "model.layers.0.self_attn.k_proj.weight": [1024, 1024],
    "model.layers.0.self_attn.v_proj.weight": [1024, 1024],
    "model.layers.0.self_attn.o_proj.weight": [1024, 1024],
    "model.layers.0.mlp.gate_proj.weight": [3072, 1024],
    "model.layers.0.mlp.up_proj.weight": [3072, 1024],
    "model.layers.0.mlp.down_proj.weight": [1024, 3072],
    "model.norm.weight": [1024],
    "lm_head.weight": [151936, 1024],
    # some families put a projection-shaped child under lm_head; it must never be trained
    "lm_head.dense.weight": [1024, 1024],
}

GEMMA_WEIGHTS = {
    "model.embed_tokens.weight": [262144, 1152],
    "model.layers.0.self_attn.q_proj.weight": [1152, 1152],
    "model.layers.0.self_attn.k_proj.weight": [256, 1152],
    "model.layers.0.self_attn.v_proj.weight": [256, 1152],
    "model.layers.0.self_attn.o_proj.weight": [1152, 1152],
    "model.layers.0.mlp.gate_proj.weight": [6912, 1152],
    "model.layers.0.mlp.up_proj.weight": [6912, 1152],
    "model.layers.0.mlp.down_proj.weight": [1152, 6912],
    "lm_head.weight": [262144, 1152],
}

MOE_WEIGHTS = {
    "model.embed_tokens.weight": [32000, 2048],
    "model.layers.0.self_attn.q_proj.weight": [2048, 2048],
    "model.layers.0.self_attn.k_proj.weight": [512, 2048],
    "model.layers.0.self_attn.v_proj.weight": [512, 2048],
    "model.layers.0.self_attn.o_proj.weight": [2048, 2048],
    "model.layers.0.mlp.gate.weight": [64, 2048],
    "lm_head.weight": [32000, 2048],
}

for _e in range(64):
    MOE_WEIGHTS[f"model.layers.0.mlp.experts.{_e}.gate_proj.weight"] = [1024, 2048]
    MOE_WEIGHTS[f"model.layers.0.mlp.experts.{_e}.up_proj.weight"] = [1024, 2048]
    MOE_WEIGHTS[f"model.layers.0.mlp.experts.{_e}.down_proj.weight"] = [2048, 1024]

GPT2_WEIGHTS = {
    "transformer.wte.weight": [50257, 768],
    "transformer.h.0.attn.c_attn.weight": [2304, 768],
    "transformer.h.0.attn.c_proj.weight": [768, 768],
    "transformer.h.0.mlp.c_fc.weight": [3072, 768],
    "transformer.h.0.mlp.c_proj.weight": [768, 3072],
    "lm_head.weight": [50257, 768],
}


def make_model(tmp_path: Path, config: dict, weights: dict, chat_template=None, name="m") -> Path:
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps(config))
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": {k: "model.safetensors" for k in weights}})
    )
    shapes = {k: v for k, v in weights.items()}
    (d / "weight_shapes.json").write_text(json.dumps(shapes))
    if chat_template is not None:
        (d / "tokenizer_config.json").write_text(json.dumps({"chat_template": chat_template}))
    (d / "tokenizer.json").write_text("{}")
    return d


QWEN_CFG = {
    "architectures": ["Qwen3ForCausalLM"],
    "hidden_size": 1024,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 3072,
    "tie_word_embeddings": True,
    "vocab_size": 151936,
}

GEMMA_CFG = {
    "architectures": ["Gemma3ForCausalLM"],
    "text_config": {
        "hidden_size": 1152,
        "num_hidden_layers": 26,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "intermediate_size": 6912,
    },
    "vision_config": {"hidden_size": 768},
    "tie_word_embeddings": True,
}

MOE_CFG = {
    "architectures": ["OlmoeForCausalLM"],
    "hidden_size": 2048,
    "num_hidden_layers": 16,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "num_experts": 64,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 1024,
}

GPT2_CFG = {"architectures": ["GPT2LMHeadModel"], "n_embd": 768, "n_layer": 12, "n_head": 12}


def test_qwen_targets_from_real_weight_names(tmp_path):
    p = detect(
        make_model(
            tmp_path,
            QWEN_CFG,
            QWEN_WEIGHTS,
            chat_template="{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}",
        )
    )
    assert p.arch == "qwen3"
    assert "q_proj" in p.lora_targets and "down_proj" in p.lora_targets
    assert "embed_tokens" not in p.lora_targets
    assert "lm_head" not in p.lora_targets
    assert "dense" not in p.lora_targets, "a projection under lm_head must stay frozen"
    assert p.attention == "gqa"
    assert p.n_kv_heads == 8 and p.n_heads == 16
    assert p.has_chat_template is True
    assert p.is_moe is False


def test_arch_name_does_not_decide_targets(tmp_path):
    """GPT-2-style names must be found without a whitelist entry for 'gpt2'."""
    p = detect(make_model(tmp_path, GPT2_CFG, GPT2_WEIGHTS))
    assert set(p.lora_targets) >= {"c_attn", "c_proj", "c_fc"}
    assert "wte" not in p.lora_targets


def test_missing_template_disables_chat_mode(tmp_path):
    p = detect(make_model(tmp_path, QWEN_CFG, QWEN_WEIGHTS))
    assert p.has_chat_template is False
    assert p.chat_template is None
    assert p.default_dataset_format == "completion"


def test_gemma_multimodal_is_flagged_and_blocked(tmp_path):
    p = detect(make_model(tmp_path, GEMMA_CFG, GEMMA_WEIGHTS))
    assert p.arch.startswith("gemma3")
    assert p.modality == "image-text"
    assert p.processor_available is True
    with pytest.raises(ValueError, match="multimodal|Bild|modality"):
        p.require_trainable()


def test_moe_default_is_shared_attention(tmp_path):
    p = detect(
        make_model(
            tmp_path,
            MOE_CFG,
            MOE_WEIGHTS,
            chat_template="{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}",
        )
    )
    assert p.is_moe is True
    assert p.moe_experts == 64
    assert p.moe_strategy == "shared_attention"
    assert not any("experts." in t for t in p.lora_targets)
    assert p.moe_note


def test_moe_all_experts_adds_expert_targets(tmp_path):
    p = detect(make_model(tmp_path, MOE_CFG, MOE_WEIGHTS), moe_strategy="all_experts")
    assert any("experts." in t for t in p.lora_targets)
    assert p.moe_note


def test_moe_router_strategy_warns(tmp_path):
    p = detect(make_model(tmp_path, MOE_CFG, MOE_WEIGHTS), moe_strategy="router")
    assert any("routing" in w.lower() for w in p.warnings)


def test_estimate_marks_moe_active_vs_total(tmp_path):
    p = detect(make_model(tmp_path, MOE_CFG, MOE_WEIGHTS))
    e = estimate(p, seq_len=1024)
    assert e.params_b > 1.0
    assert e.is_moe is True


def test_base_hash_is_stable_and_content_based(tmp_path):
    d = make_model(tmp_path, QWEN_CFG, QWEN_WEIGHTS)
    h1 = detect(d).base_hash
    h2 = detect(d).base_hash
    assert h1 == h2 and len(h1) == 16
    (d / "config.json").write_text(json.dumps({**QWEN_CFG, "hidden_size": 2048}))
    assert detect(d).base_hash != h1


OLMOE_CFG = {
    "architectures": ["OlmoeForCausalLM"],
    "hidden_size": 2048,
    "num_hidden_layers": 16,
    "num_attention_heads": 16,
    "num_key_value_heads": 16,
    "num_experts": 64,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 1024,
    "vocab_size": 50304,
}


def test_moe_param_counts_use_index_totals(tmp_path):
    d = make_model(tmp_path, OLMOE_CFG, MOE_WEIGHTS, name="olmoe")
    (d / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 13_842_000_000}, "weight_map": {k: "s" for k in MOE_WEIGHTS}})
    )
    p = detect(d)
    assert 6.5 < p.params_b < 7.2
    assert 1.0 < p.active_params_b < 1.6
    assert p.active_params_b < p.params_b


def test_moe_active_params_are_never_zero(tmp_path):
    p = detect(make_model(tmp_path, OLMOE_CFG, MOE_WEIGHTS, name="olmoe2"))
    assert p.active_params_b > 0.1


MODULE_EXPERT_WEIGHTS = {
    "model.layers.0.block_sparse_moe.experts.0.w1.weight": [32, 64],
    "model.layers.0.block_sparse_moe.experts.0.w2.weight": [64, 32],
    "model.layers.0.block_sparse_moe.experts.0.w3.weight": [32, 64],
    "model.layers.0.self_attn.q_proj.weight": [64, 64],
}
MODULE_EXPERT_CFG = {
    "architectures": ["MixtralForCausalLM"],
    "hidden_size": 64,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_local_experts": 8,
    "num_experts_per_tok": 2,
    "intermediate_size": 32,
}


def test_expert_pattern_uses_the_real_path(tmp_path):
    d = make_model(tmp_path, MODULE_EXPERT_CFG, MODULE_EXPERT_WEIGHTS, name="mixtral")
    d.joinpath("config.json").write_text(json.dumps(MODULE_EXPERT_CFG))
    p = detect(d, moe_strategy="all_experts")
    assert "block_sparse_moe.experts.*.w1" in p.lora_targets
    assert "block_sparse_moe.experts.*.w3" in p.lora_targets


GRANITE_CFG = {
    "architectures": ["GraniteMoeForCausalLM"],
    "model_type": "granitemoe",
    "hidden_size": 1024,
    "num_hidden_layers": 24,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "num_local_experts": 32,
    "num_experts_per_tok": 8,
    "intermediate_size": 512,
    "vocab_size": 49155,
}


def test_granite_style_fused_experts_are_found_by_shape_not_name(tmp_path):
    """Granite-MoE names its fused tensors input_linear/output_linear - no 'experts' substring."""
    d = tmp_path / "granite"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(GRANITE_CFG))
    p = detect(d, moe_strategy="all_experts")
    assert p.fused_expert_params, "3-D expert tensors must be found without a name convention"
    assert any("gate_up_proj" in n for n in p.fused_expert_params)
    assert all(not n.startswith("layers.") for n in p.fused_expert_params)  # layer-independent suffix
    assert p.moe_experts == 32
    assert 1.0 < p.params_b < 2.0


def test_param_count_does_not_double_count_layers(tmp_path):
    """All layers present in the checkpoint must not be added twice (real Granite bug)."""
    d = tmp_path / "granite-full"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({**GRANITE_CFG, "num_hidden_layers": 2}))
    shapes = {"model.embed_tokens.weight": [100, 1024], "lm_head.weight": [100, 1024]}
    for layer in range(2):
        shapes[f"model.layers.{layer}.block_sparse_moe.input_linear.weight"] = [32, 1024, 1024]
        shapes[f"model.layers.{layer}.block_sparse_moe.output_linear.weight"] = [32, 1024, 512]
        shapes[f"model.layers.{layer}.self_attn.q_proj.weight"] = [1024, 1024]
    (d / "weight_shapes.json").write_text(json.dumps(shapes))
    expected = sum((v[0] * v[1] * (v[2] if len(v) > 2 else 1)) for v in shapes.values()) / 1e9
    p = detect(d)
    assert abs(p.params_b - expected) < 0.01, (p.params_b, expected)


def test_active_params_use_the_routing_ratio(tmp_path):
    d = tmp_path / "granite-active"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({**GRANITE_CFG, "num_hidden_layers": 1}))
    shapes = {
        "model.embed_tokens.weight": [100, 1024],
        "model.layers.0.block_sparse_moe.input_linear.weight": [32, 1024, 1024],
        "model.layers.0.block_sparse_moe.output_linear.weight": [32, 1024, 512],
        "model.layers.0.self_attn.q_proj.weight": [1024, 1024],
    }
    (d / "weight_shapes.json").write_text(json.dumps(shapes))
    p = detect(d)
    # 8 of 32 experts active -> experts shrink to a quarter, backbone stays
    assert 0.0 < p.active_params_b < p.params_b * 0.6
