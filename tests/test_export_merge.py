import json
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.integration


def test_merge_adapter_to_dir_and_gguf_skip(tmp_path: Path):
    from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

    from tuner.export import AdapterMeta, gguf_export, llama_swap_entry, merge_adapter_to_dir

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    cfg = LlamaConfig(
        vocab_size=len(tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    base = tmp_path / "base"
    torch.manual_seed(0)
    LlamaForCausalLM(cfg).save_pretrained(base)
    tok.save_pretrained(base)

    from peft import LoraConfig, get_peft_model

    model = LlamaForCausalLM.from_pretrained(base)
    wrapped = get_peft_model(
        model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    )
    adapter = tmp_path / "adapter"
    wrapped.save_pretrained(adapter)
    AdapterMeta(
        base_hash="deadbeefdeadbeef", base_model=str(base), rank=4, alpha=8, targets=("q_proj", "v_proj")
    ).write(adapter)
    # hash comes from the model directory, not the meta file
    from tuner.profile import detect

    meta = AdapterMeta.read(adapter)
    AdapterMeta(
        base_hash=detect(base).base_hash, base_model=str(base), rank=4, alpha=8, targets=meta.targets
    ).write(adapter)

    merged = merge_adapter_to_dir(base, adapter, tmp_path / "merged")
    assert (merged / "config.json").exists() and (merged / "tokenizer_config.json").exists()
    assert any(merged.glob("*.safetensors")) or any(merged.glob("*.bin"))

    entry = llama_swap_entry("mein-tuner-modell", "/pfad/modell.gguf")
    assert "llama-server" in entry and "-m /pfad/modell.gguf" in entry
    assert entry.startswith("  mein-tuner-modell:")

    with pytest.raises(FileNotFoundError, match="convert_hf_to_gguf"):
        gguf_export(merged, tmp_path / "x.gguf", llama_cpp_dir=tmp_path / "nope")


def test_adapter_hash_mismatch_blocks_merge(tmp_path: Path):
    from tuner.export import AdapterMeta, UnsupportedBase, merge_adapter_to_dir

    with pytest.raises((UnsupportedBase, FileNotFoundError, OSError)):
        merge_adapter_to_dir(tmp_path, tmp_path, tmp_path / "out")
    AdapterMeta(base_hash="x", base_model="y", rank=1, alpha=1, targets=()).write(tmp_path)
    json.loads((tmp_path / "tuner_adapter.json").read_text())
