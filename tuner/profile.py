"""Capability detection for any decoder LLM: what to adapt, how, and whether it is trainable.

Deliberately not a model whitelist: LoRA target modules are derived from the module names that
actually exist in the checkpoint, and architecture facts come from config.json.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tuner.hardware import ModelEstimate

PROJ_FAMILIES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "query",
    "key",
    "value",
    "dense",
    "c_attn",
    "c_proj",
    "c_fc",
    "fc1",
    "fc2",
    "Wqkv",
    "out_proj",
    "qkv",
    "w1",
    "w2",
    "w3",
)
EXCLUDE_PARTS = ("embed", "lm_head", "wte", "wpe", "norm", "rotary", "position_embeddings")
MODEL_TYPE_ALIASES = {
    "qwen3forcausallm": "qwen3",
    "qwen2forcausallm": "qwen2",
    "qwen3moeforcausallm": "qwen3_moe",
    "gemma3forcausallm": "gemma3",
    "gemma3textmodel": "gemma3_text",
    "llamaforcausallm": "llama",
    "olmoeForCausalLM".lower(): "olmoe",
    "gpt2lmheadmodel": "gpt2",
    "mistralforcausallm": "mistral",
    "phiforcausallm": "phi",
    "ph3forcausallm": "phi3",
    "falconforcausallm": "falcon",
}


@dataclass(frozen=True)
class ModelProfile:
    model_dir: str
    arch: str
    params_b: float
    active_params_b: float
    hidden_size: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    attention: str
    tied_embeddings: bool
    chat_template: str | None
    has_chat_template: bool
    default_dataset_format: str
    lora_targets: tuple[str, ...]
    is_moe: bool
    moe_experts: int
    moe_strategy: str
    moe_note: str
    modality: str
    processor_available: bool
    base_hash: str
    weight_names_source: str
    bnb_quantizable: float = 1.0
    fused_expert_params: tuple[str, ...] = ()
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def require_trainable(self) -> None:
        if self.modality != "text":
            raise ValueError(
                f"model is multimodal (modality={self.modality}). v1 trains text-only decoder LLMs; "
                "image/audio pipelines are a documented extension point in SPEC.md 3.1 rule 6. "
                "Use a text-only checkpoint of the same family."
            )
        if not self.lora_targets:
            raise ValueError(
                "no LoRA target modules detected - the checkpoint exposes no known projection names. "
                "Refusing to guess; inspect weight names with `tuner inspect`."
            )

    def estimate(self, seq_len: int, batch: int = 1) -> ModelEstimate:
        return ModelEstimate(
            quantizable=self.bnb_quantizable,
            params_b=self.params_b,
            trainable_m=self.trainable_estimate_m(),
            seq_len=seq_len,
            hidden_size=self.hidden_size,
            n_layers=self.n_layers,
            is_moe=self.is_moe,
        )

    def trainable_estimate_m(self, rank: int = 16) -> float:
        """r * (d + k) per target, summed over layers - the formula from Part 1.

        Fused expert parameters get one adapter block per expert, i.e. E * r * (d + k).
        """
        targets = len(self.lora_targets)
        per_layer = targets * rank * 2 * self.hidden_size
        if self.moe_strategy == "all_experts" and self.fused_expert_params:
            per_layer = 0
            for experts, d, k in self._fused_expert_specs:
                per_layer += experts * rank * (d + k)
        return per_layer * self.n_layers / 1e6

    _fused_expert_specs: tuple[tuple[int, int, int], ...] = ()

    def as_dict(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if not k.startswith("_")}
        d["lora_targets"] = list(self.lora_targets)
        d["warnings"] = list(self.warnings)
        return d


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _safetensors_shapes(path: Path | str) -> dict[str, list[int]]:
    path = Path(path)
    with path.open("rb") as fh:
        raw = fh.read(8)
        if len(raw) < 8:
            return {}
        (n,) = struct.unpack("<Q", raw)
        header = json.loads(fh.read(n) or b"{}")
    return {k: v["shape"] for k, v in header.items() if isinstance(v, dict) and "shape" in v}


def _weight_names_and_shapes(model_dir: Path) -> tuple[dict[str, list[int]], str]:
    shapes_file = model_dir / "weight_shapes.json"
    index_file = model_dir / "model.safetensors.index.json"
    if shapes_file.exists():
        return _read_json(shapes_file), "weight_shapes.json"
    shards = sorted(model_dir.glob("*.safetensors"))
    if shards:
        shapes: dict[str, list[int]] = {}
        for shard in shards:
            shapes.update(_safetensors_shapes(shard))
        if shapes:
            return shapes, "safetensors headers"
    if index_file.exists():
        index = _read_json(index_file)
        return {name: [] for name in index.get("weight_map", {})}, "index (names only)"
    return {}, "config only"


def _text_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("text_config", cfg)


def _arch_of(cfg: dict[str, Any]) -> str:
    archs = cfg.get("architectures") or []
    raw = str(archs[0]) if archs else str(cfg.get("model_type", "unknown"))
    key = raw.lower()
    return MODEL_TYPE_ALIASES.get(key, key.replace("forcausallm", ""))


def _lora_targets(shapes: dict[str, list[int]], strategy: str) -> tuple[str, ...]:
    targets: set[str] = set()
    for name, shape in shapes.items():
        if not name.endswith(".weight"):
            continue
        if len(shape) not in (0, 2):
            continue
        parts = name[: -len(".weight")].split(".")
        leaf = parts[-1]
        if leaf not in PROJ_FAMILIES:
            continue
        if any(bad in name for bad in EXCLUDE_PARTS):
            continue
        if ".experts." in name:
            if strategy == "all_experts":
                # keep the real path, replace only the expert index: block_sparse_moe.experts.*.w1
                before, _, after = name.partition(".experts.")
                tail = after.split(".", 1)[1] if "." in after else after
                targets.add(f"{before.split('.')[-1]}.experts.*.{tail.replace('.weight', '')}")
            continue
        if leaf == "gate" and strategy == "router":
            targets.add("mlp.gate")
            continue
        targets.add(leaf)
    if strategy == "router":
        targets.add("mlp.gate")
    return tuple(sorted(targets))


@dataclass(frozen=True)
class ModelProbe:
    quantizable: float = 1.0
    fused_expert_params: tuple[str, ...] = ()
    fused_expert_specs: tuple[tuple[int, int, int], ...] = ()

    @property
    def has_fused_experts(self) -> bool:
        return bool(self.fused_expert_params)


def probe_model(model_dir: str | Path, max_params_b: float = 400.0) -> ModelProbe:
    """Instantiate the architecture on the meta device: no RAM, no download.

    Tells us (a) how much of the model bitsandbytes can actually quantize and (b) the names and
    shapes of fused expert parameters, which LoRA can only reach through PEFT target_parameters.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        cfg = AutoConfig.from_pretrained(str(model_dir))
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
    except Exception:  # pragma: no cover - config not instantiable without custom code
        return ModelProbe()
    total = sum(p.numel() for p in model.parameters())
    if total == 0 or total / 1e9 > max_params_b:  # pragma: no cover
        return ModelProbe()
    linear = sum(p.numel() for m in model.modules() if isinstance(m, torch.nn.Linear) for p in m.parameters())
    names: list[str] = []
    specs: list[tuple[int, int, int]] = []
    for name, param in model.named_parameters():
        # A 3-D parameter in a decoder LLM is a fused expert tensor. Naming it after "experts"
        # would miss Granite-MoE (input_linear/output_linear) and DeepSeek-style layouts.
        if param.dim() == 3 and "embed" not in name:
            suffix = name.split(".layers.", 1)[-1]
            suffix = suffix.split(".", 1)[1] if suffix[0].isdigit() and "." in suffix else suffix
            if suffix not in names:
                names.append(suffix)
                e, d, k = (int(x) for x in param.shape)
                specs.append((e, d, k))
    return ModelProbe(
        quantizable=linear / total,
        fused_expert_params=tuple(names),
        fused_expert_specs=tuple(specs),
    )


def quantizable_fraction(model_dir: str | Path, max_params_b: float = 400.0) -> float:
    """Share of parameters that live in `nn.Linear` (and therefore can be 4-bit quantized).

    Fused-expert implementations (OLMoE, DeepSeek-style) keep experts in one 3D Parameter, which
    bitsandbytes leaves in bf16 - the planner must know that before promising a 4-bit fit.
    Instantiated on the meta device, so this costs no RAM and no download.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        cfg = AutoConfig.from_pretrained(str(model_dir))
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
    except Exception:  # pragma: no cover - config not instantiable without weights
        return 1.0
    total = sum(p.numel() for p in model.parameters())
    if total == 0:
        return 1.0
    if total / 1e9 > max_params_b:
        return 1.0
    linear = sum(p.numel() for m in model.modules() if isinstance(m, torch.nn.Linear) for p in m.parameters())
    return linear / total


def _count_params(shapes: dict[str, list[int]], cfg: dict[str, Any]) -> tuple[float, float]:
    """Total and per-token-active parameter count in billions.

    Checkpoints from large models often ship only partial shards or a single layer in the index;
    the observed layer is therefore extrapolated by depth, which is what the config states.
    """
    tc = _text_cfg(cfg)
    layers = int(tc.get("num_hidden_layers", tc.get("n_layer", 1)) or 1)
    index_meta = _index_total_bytes(d=None)
    if index_meta and shapes:
        return _count_from_index(index_meta, cfg)
    if shapes:
        import re as _re

        any_layer = _re.compile(r"\.(?:layers|h)\.\d+\.")
        layer_keys = [k for k in shapes if ".layers.0." in k or ".h.0." in k]
        if layer_keys:
            layer_sum = sum(_numel(shapes[k]) for k in layer_keys)
            # everything that is *not* part of any transformer block belongs to the backbone
            non_layer = sum(_numel(v) for k, v in shapes.items() if not any_layer.search(k))
            total = layer_sum * layers + non_layer
        else:
            total = sum(_numel(v) for v in shapes.values())
        if total > 0:
            active: float = float(total)
            if int(tc.get("num_experts") or tc.get("num_local_experts") or 1) > 1:
                active = float(_moe_active(shapes, cfg, layers, total))
            return total / 1e9, active / 1e9
    return _count_params_from_config(cfg)


def _count_params_from_config(cfg: dict[str, Any]) -> tuple[float, float]:
    tc = _text_cfg(cfg)
    layers = int(tc.get("num_hidden_layers", tc.get("n_layer", 1)) or 1)
    hidden = int(tc.get("hidden_size", tc.get("n_embd", 1024)))
    vocab = int(tc.get("vocab_size", 32000))
    inter = int(tc.get("intermediate_size", 4 * hidden))
    n_heads = int(tc.get("num_attention_heads", tc.get("n_head", 8)) or 8)
    kv = int(tc.get("num_key_value_heads", n_heads) or n_heads)
    head_dim = int(tc.get("head_dim") or hidden // max(1, n_heads))
    experts = int(tc.get("num_experts") or tc.get("num_local_experts") or 1)
    moe_inter = int(tc.get("moe_intermediate_size") or inter)
    attn = hidden * (n_heads * head_dim) + 2 * hidden * (kv * head_dim) + (n_heads * head_dim) * hidden
    ffn = experts * 3 * hidden * moe_inter if experts > 1 else 3 * hidden * inter
    embed = vocab * hidden * (1 if cfg.get("tie_word_embeddings") else 2)
    total = embed + layers * (attn + ffn)
    if experts > 1:
        used = int(tc.get("num_experts_per_tok", 2) or 2)
        active = embed + layers * (attn + used * 3 * hidden * moe_inter)
    else:
        active = total
    return total / 1e9, active / 1e9


def _index_total_bytes(d: Any) -> int:
    return int(getattr(d, "_index_bytes", 0) or 0)


def _count_from_index(total_bytes: int, cfg: dict[str, Any]) -> tuple[float, float]:
    """Exact totals from the safetensors index, active share from the MoE config."""
    total_b = total_bytes / 2 / 1e9  # checkpoints are bf16/f16
    cfg_total, cfg_active = _count_params_from_config(cfg)
    if cfg_total <= 0:
        return total_b, total_b
    return total_b, total_b * (cfg_active / cfg_total)


def _numel(shape: list[int]) -> int:
    n = 1
    for dim in shape:
        n *= int(dim)
    return n


def _moe_active(shapes: dict[str, list[int]], cfg: dict[str, Any], layers: int, total: int) -> float:
    """Per-token active parameters: total minus the experts that are not routed to."""
    tc = _text_cfg(cfg)
    per_tok = int(tc.get("num_experts_per_tok") or 2)
    experts = int(tc.get("num_experts") or tc.get("num_local_experts") or 1)
    if experts <= 1:
        return total
    fused = [shape for shape in shapes.values() if len(shape) == 3]
    if fused:
        # shapes already cover every layer; multiplying by depth again would double count
        frozen = sum(_numel(shape) for shape in fused) * (experts - per_tok) / experts
        return float(max(total * 0.01, total - frozen))
    moe_inter = int(tc.get("moe_intermediate_size") or tc.get("intermediate_size") or 0)
    hidden = int(tc.get("hidden_size") or 1024)
    if moe_inter:
        frozen = layers * (experts - per_tok) * 3 * hidden * moe_inter
        return float(max(total * 0.01, total - frozen))
    return total


def _base_hash(model_dir: Path, files: tuple[str, ...] = ("config.json", "tokenizer_config.json")) -> str:
    h = hashlib.sha256()
    for name in files:
        p = model_dir / name
        if p.exists():
            h.update(name.encode())
            h.update(p.read_bytes())
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        h.update(b"index")
        h.update(index.read_bytes()[:4096])
    return h.hexdigest()[:16]


def resolve_model_dir(model_dir: str | Path) -> Path:
    """Local directory, or a HF repo id which is downloaded once and then cached."""
    d = Path(model_dir)
    if d.exists():
        return d
    if "/" not in str(model_dir):
        raise FileNotFoundError(f"{model_dir!r} is neither a local directory nor a HF repo id (owner/name)")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover
        raise FileNotFoundError(f"{model_dir!r} is not local and huggingface_hub is missing") from exc
    try:
        return Path(snapshot_download(repo_id=str(model_dir)))
    except Exception as exc:
        hint = ""
        if "gated" in str(exc).lower() or "401" in str(exc):
            hint = " This repo is gated: accept the license on huggingface.co and set HF_TOKEN."
        raise FileNotFoundError(f"cannot resolve {model_dir!r}: {exc}.{hint}") from exc


def detect(model_dir: str | Path, moe_strategy: str = "shared_attention") -> ModelProfile:
    d = resolve_model_dir(model_dir)
    if not (d / "config.json").exists():
        raise FileNotFoundError(f"{d} has no config.json - not a HF model directory")
    cfg = _read_json(d / "config.json")
    tc = _text_cfg(cfg)
    shapes, source = _weight_names_and_shapes(d)
    index_path = d / "model.safetensors.index.json"
    index_bytes = 0
    if index_path.exists():
        meta = _read_json(index_path).get("metadata") or {}
        if int(meta.get("total_size", 0) or 0) > 1_000_000:
            index_bytes = int(meta["total_size"])

    arch = _arch_of(cfg)
    n_heads = int(tc.get("num_attention_heads", tc.get("n_head", 1)) or 1)
    n_kv = int(tc.get("num_key_value_heads", n_heads) or n_heads)
    hidden = int(tc.get("hidden_size", tc.get("n_embd", 0)) or 0)
    layers = int(tc.get("num_hidden_layers", tc.get("n_layer", 0)) or 0)
    experts = int(tc.get("num_experts", tc.get("num_local_experts", 1)) or 1)
    is_moe = experts > 1

    warnings: list[str] = []
    if moe_strategy not in {"shared_attention", "all_experts", "router"}:
        raise ValueError(f"unknown moe_strategy {moe_strategy!r}")
    if is_moe and moe_strategy == "router":
        warnings.append(
            "moe_strategy=router adapts the router itself: routing can collapse onto a few experts "
            "while the loss still looks healthy. Watch expert load balance."
        )
    probe = probe_model(d) if is_moe else ModelProbe()
    needs_fused = probe.quantizable < 0.95 and not probe.has_fused_experts
    if is_moe and moe_strategy == "all_experts" and needs_fused:
        raise ValueError(
            f"all_experts is not possible for this checkpoint: only {probe.quantizable:.0%} of its "
            "parameters are nn.Linear modules and no fused expert parameters were found either. "
            "Use moe_strategy=shared_attention."
        )
    if is_moe and moe_strategy == "all_experts":
        warnings.append(
            f"moe_strategy=all_experts trains LoRA on all {experts} experts per layer: "
            "trainable parameters grow by that factor."
        )

    templates = _chat_template(d)
    targets = _lora_targets(shapes, moe_strategy)
    if is_moe and moe_strategy == "all_experts" and probe.has_fused_experts:
        targets = tuple(t for t in targets if ".experts." not in t)
    if is_moe and moe_strategy == "shared_attention" and not any("experts." in t for t in targets):
        note = (
            f"MoE: {experts} experts frozen (moe_strategy=shared_attention); only attention and dense "
            "layers are adapted. Use --moe-strategy all_experts for expert-level specialisation."
        )
    elif is_moe and moe_strategy == "all_experts" and probe.has_fused_experts:
        note = (
            f"MoE: {experts} fused experts adapted via PEFT target_parameters "
            f"({', '.join(probe.fused_expert_params)}); the base weights stay bf16 "
            "because bitsandbytes cannot quantize them."
        )
    elif is_moe:
        note = f"MoE: {experts} experts targeted by strategy {moe_strategy}."
    else:
        note = ""

    total_b, active_b = _count_params(shapes, cfg)
    if index_bytes:
        total_b, active_b = _count_from_index(index_bytes, cfg)
    has_vision = bool(cfg.get("vision_config") or cfg.get("audio_config"))
    has_processor_file = (d / "preprocessor_config.json").exists() or (d / "processor_config.json").exists()
    modality = "image-text" if (has_vision or has_processor_file) else "text"
    processor_available = has_vision or has_processor_file

    quantizable = probe.quantizable if is_moe else 1.0
    if is_moe and quantizable < 0.95 and moe_strategy != "all_experts":
        warnings.append(
            f"only {quantizable:.0%} of parameters live in nn.Linear: fused expert tensors are not "
            "4-bit quantizable by bitsandbytes, so QLoRA cannot shrink this model."
        )
    if is_moe and quantizable < 0.95 and moe_strategy == "all_experts":
        warnings.append(
            f"fused experts stay in bf16 ({quantizable:.0%} quantizable), so the model needs its full "
            "size in memory - only viable with enough VRAM or explicit CPU offload."
        )

    return ModelProfile(
        model_dir=str(d),
        arch=arch,
        params_b=round(total_b, 3),
        active_params_b=round(active_b, 3),
        hidden_size=hidden,
        n_layers=layers,
        n_heads=n_heads,
        n_kv_heads=n_kv,
        attention="gqa" if n_kv < n_heads else "mha",
        tied_embeddings=bool(cfg.get("tie_word_embeddings", False)),
        chat_template=templates,
        has_chat_template=templates is not None,
        default_dataset_format="chat" if templates is not None else "completion",
        lora_targets=targets,
        is_moe=is_moe,
        moe_experts=experts,
        moe_strategy=moe_strategy,
        moe_note=note,
        modality=modality,
        processor_available=processor_available,
        base_hash=_base_hash(d),
        weight_names_source=source,
        bnb_quantizable=round(quantizable, 3),
        fused_expert_params=probe.fused_expert_params,
        _fused_expert_specs=probe.fused_expert_specs,
        warnings=tuple(warnings),
    )


def _chat_template(d: Path) -> str | None:
    cfg_path = d / "tokenizer_config.json"
    if not cfg_path.exists():
        return None
    cfg = _read_json(cfg_path)
    tpl = cfg.get("chat_template")
    if isinstance(tpl, list):
        tpl = next(
            (t.get("template") for t in tpl if t.get("name") == "default"),
            tpl[0].get("template") if tpl else None,
        )
    if not isinstance(tpl, str) or "{%" not in tpl:
        return None
    return tpl


def estimate(profile: ModelProfile, seq_len: int, batch: int = 1) -> ModelEstimate:
    return profile.estimate(seq_len=seq_len, batch=batch)
