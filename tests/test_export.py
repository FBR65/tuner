import json
from pathlib import Path

import pytest
import torch

from tuner.export import AdapterMeta, UnsupportedBase, merge_lora, verify_merge


def lora_pair(d_out=8, d_in=8, r=2, alpha=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(d_out, d_in, generator=g)
    a = torch.randn(r, d_in, generator=g) * 0.1
    b = torch.randn(d_out, r, generator=g) * 0.1
    return base, a, b, alpha, r


def test_merge_matches_definition():
    base, a, b, alpha, r = lora_pair()
    merged = merge_lora(base, a, b, alpha, r)
    expected = base + (alpha / r) * (b @ a)
    assert torch.allclose(merged, expected, atol=1e-6)


def test_adapter_and_merged_logits_agree():
    base, a, b, alpha, r = lora_pair(16, 12, 4, 8, seed=3)
    x = torch.randn(12, 5, generator=torch.Generator().manual_seed(9))
    adapter_out = base @ x + (alpha / r) * (b @ (a @ x))
    merged_out = merge_lora(base, a, b, alpha, r) @ x
    assert torch.allclose(adapter_out, merged_out, atol=1e-2)


def test_merge_preserves_shape_and_dtype():
    base, a, b, alpha, r = lora_pair()
    merged = merge_lora(base, a, b, alpha, r)
    assert merged.shape == base.shape and merged.dtype == base.dtype


def test_shape_mismatch_is_rejected():
    base, a, b, alpha, r = lora_pair()
    with pytest.raises(ValueError, match="shape"):
        merge_lora(base, a[:, :-1], b, alpha, r)


def test_zero_rank_is_rejected():
    base, a, b, alpha, r = lora_pair()
    with pytest.raises(ValueError, match="rank"):
        merge_lora(base, a, b, alpha, 0)


def test_adapter_meta_roundtrip(tmp_path: Path):
    meta = AdapterMeta(base_hash="abc123", base_model="Qwen/Qwen3-0.6B", rank=16, alpha=32,
                       targets=("q_proj", "v_proj"))
    path = meta.write(tmp_path)
    loaded = AdapterMeta.read(path)
    assert loaded == meta


def test_adapter_for_other_base_is_refused(tmp_path: Path):
    meta = AdapterMeta(base_hash="abc123", base_model="Qwen/Qwen3-0.6B", rank=16, alpha=32,
                       targets=("q_proj",))
    path = meta.write(tmp_path)
    with pytest.raises(UnsupportedBase, match="abc123"):
        AdapterMeta.ensure_compatible(path, current_base_hash="def456")


def test_adapter_compatible_when_hash_matches(tmp_path: Path):
    meta = AdapterMeta(base_hash="abc123", base_model="m", rank=8, alpha=16, targets=("q_proj",))
    path = meta.write(tmp_path)
    AdapterMeta.ensure_compatible(path, current_base_hash="abc123")


def test_verify_merge_reports_max_diff():
    base, a, b, alpha, r = lora_pair(16, 12, 4, 8, seed=11)
    x = torch.randn(12, 7, generator=torch.Generator().manual_seed(2))
    diff = verify_merge(base, a, b, alpha, r, x)
    assert diff < 1e-2


def test_gguf_export_without_llama_cpp_is_honest_skip(tmp_path: Path):
    from tuner.export import gguf_export

    with pytest.raises(FileNotFoundError, match="llama.cpp|convert_hf_to_gguf"):
        gguf_export(tmp_path, tmp_path / "out.gguf", llama_cpp_dir=None)
