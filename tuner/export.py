"""Adapter metadata, LoRA merging and GGUF export.

Merging is verified by comparing logits of the adapter path against the merged path - an export
that "succeeds" while producing a broken model is the failure mode this guards against.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

META_FILE = "tuner_adapter.json"


class UnsupportedBase(RuntimeError):
    pass


@dataclass(frozen=True)
class AdapterMeta:
    base_hash: str
    base_model: str
    rank: int
    alpha: int
    targets: tuple[str, ...]
    version: int = 1

    def write(self, directory: str | Path) -> Path:
        path = Path(directory) / META_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "version": self.version,
                    "base_hash": self.base_hash,
                    "base_model": self.base_model,
                    "rank": self.rank,
                    "alpha": self.alpha,
                    "targets": list(self.targets),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return path

    @classmethod
    def read(cls, path: str | Path) -> AdapterMeta:
        p = Path(path)
        if p.is_dir():
            p = p / META_FILE
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls(
            base_hash=data["base_hash"],
            base_model=data["base_model"],
            rank=int(data["rank"]),
            alpha=int(data["alpha"]),
            targets=tuple(data["targets"]),
            version=int(data.get("version", 1)),
        )

    @classmethod
    def ensure_compatible(cls, path: str | Path, current_base_hash: str) -> AdapterMeta:
        meta = cls.read(path)
        if meta.base_hash != current_base_hash:
            raise UnsupportedBase(
                f"adapter was trained on base {meta.base_hash} ({meta.base_model}) but the current "
                f"base is {current_base_hash}. Loading it would silently apply deltas to other weights."
            )
        return meta


def merge_lora(base: Any, a: Any, b: Any, alpha: float, rank: int) -> Any:
    """W' = W0 + (alpha/rank) * B @ A, exactly as Part 1 derives it."""
    if rank <= 0:
        raise ValueError("rank must be positive")
    if a.dim() != 2 or b.dim() != 2 or base.dim() != 2:
        raise ValueError(f"expected 2D tensors, got {tuple(base.shape)}, {tuple(a.shape)}, {tuple(b.shape)}")
    if a.shape[0] != rank:
        raise ValueError(f"rank {rank} does not match A shape {tuple(a.shape)} (shape mismatch)")
    if b.shape[1] != rank:
        raise ValueError(f"rank {rank} does not match B shape {tuple(b.shape)} (shape mismatch)")
    if b.shape[0] != base.shape[0] or a.shape[1] != base.shape[1]:
        raise ValueError(
            f"adapter shapes A{tuple(a.shape)}/B{tuple(b.shape)} do not match "
            f"base {tuple(base.shape)} (shape mismatch)"
        )
    return base + (alpha / rank) * (b @ a)


def verify_merge(base: Any, a: Any, b: Any, alpha: float, rank: int, x: Any) -> float:
    """Max abs difference between adapter path and merged path for the same input."""
    adapter = base @ x + (alpha / rank) * (b @ (a @ x))
    merged = merge_lora(base, a, b, alpha, rank) @ x
    return float((adapter - merged).abs().max())


def gguf_export(model_dir: str | Path, out_file: str | Path, llama_cpp_dir: str | Path | None) -> Path:
    script = None
    if llama_cpp_dir is not None:
        candidate = Path(llama_cpp_dir) / "convert_hf_to_gguf.py"
        if candidate.exists():
            script = candidate
    if script is None:
        raise FileNotFoundError(
            "llama.cpp convert_hf_to_gguf.py not found. GGUF export is skipped, not faked: "
            "clone llama.cpp and pass --llama-cpp <dir>."
        )
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            __import__("sys").executable,
            str(script),
            str(model_dir),
            "--outfile",
            str(out),
            "--outtype",
            "f16",
        ],
        check=True,
    )
    return out


def merge_adapter_to_dir(
    model_dir: str | Path,
    adapter_dir: str | Path,
    out_dir: str | Path,
    dtype: str = "float16",
) -> Path:
    """Bake the LoRA adapter into a full model directory (needed for GGUF conversion)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from tuner.profile import detect

    AdapterMeta.ensure_compatible(adapter_dir, detect(model_dir).base_hash)
    torch_dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
    base = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch_dtype, low_cpu_mem_usage=True)
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out))
    AutoTokenizer.from_pretrained(model_dir).save_pretrained(str(out))
    return out


def llama_swap_entry(name: str, gguf_path: str | Path, port_var: str = "${PORT}", ctx: int = 4096) -> str:
    """Ready-to-paste llama-swap model entry (llama-swap drives llama.cpp)."""
    return (
        f"  {name}:\n"
        f"    cmd: >\n"
        f"      llama-server\n"
        f"      --port {port_var}\n"
        f"      -c {ctx}\n"
        f"      -m {Path(gguf_path)}\n"
        f"    ttl: 300\n"
    )
