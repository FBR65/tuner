"""Training: launcher-agnostic, DDP/FSDP-ready, with an honest preflight.

Every step of the loop is deliberately plain PyTorch so the loss events and the VRAM guard are
ours: prompt tokens are masked, batches are padded to their own longest sample, and the plan is
checked before a single GPU hour is spent.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

Emit = Callable[[dict[str, Any]], None]


def masked_cross_entropy(logits: Any, labels: Any) -> Any:
    """Cross entropy over answer tokens only; raises if nothing is left to learn from."""
    import torch.nn.functional as F

    if logits.dim() == 3:
        logits = logits.reshape(-1, logits.size(-1))
        labels = labels.reshape(-1)
    if logits.shape[0] != labels.shape[0]:
        raise ValueError(f"logits {tuple(logits.shape)} and labels {tuple(labels.shape)} disagree")
    if (labels != -100).sum() == 0:
        raise ValueError("no answer tokens after masking: this batch would contribute no loss")
    return F.cross_entropy(logits, labels, ignore_index=-100)


def epoch_order(n: int, world_size: int, rank: int, seed: int, epoch: int) -> list[int]:
    order = list(range(n))
    random.Random(seed * 1000 + epoch).shuffle(order)
    return order[rank::world_size]


def steps_per_epoch(n: int, batch: int, grad_accum: int) -> int:
    micro = math.ceil(n / batch)
    return max(1, math.ceil(micro / max(1, grad_accum)))


@dataclass(frozen=True)
class DistInfo:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    initialized: bool = False


def dist_init(backend: str | None = None) -> DistInfo:
    from tuner.launcher import dist_env

    env = dist_env()
    if env.world_size <= 1:
        return DistInfo()
    import torch
    import torch.distributed as dist

    if backend is None:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
    if not dist.is_initialized():
        dist.init_process_group(backend=backend)
        # gloo-based multi-rank simulation on a 1-GPU host must not claim device 1
        if backend == "nccl" and torch.cuda.device_count() > env.local_rank:
            torch.cuda.set_device(env.local_rank)
    return DistInfo(env.rank, env.local_rank, env.world_size, True)


def _seed_everything(seed: int, rank: int = 0) -> None:
    import torch

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover
        pass
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + rank)


DDP_SMOKE_SCRIPT = """
import json, os, torch, torch.distributed as dist
from tuner.train import dist_init, epoch_order, masked_cross_entropy

dist_init(backend="gloo")
rank = dist.get_rank()
world = dist.get_world_size()

torch.manual_seed(0)
model = torch.nn.parallel.DistributedDataParallel(
    torch.nn.Sequential(torch.nn.Embedding(64, 16), torch.nn.Linear(16, 64))
)
opt = torch.optim.SGD(model.parameters(), lr=0.1)

order = epoch_order(32, world, rank, seed=7, epoch=0)
batch = torch.tensor(order)
x = batch % 64
labels = (batch + 1) % 64
labels[:2] = -100
logits = model(x)
loss = masked_cross_entropy(logits, labels)
opt.zero_grad(); loss.backward(); opt.step()

payload = {"rank": rank, "world": world, "order": order, "loss": float(loss)}
if rank == 0:
    out = os.environ["SMOKE_OUT"]
    open(os.path.join(out, "result.json"), "w").write(json.dumps(payload))
    torch.save(model.state_dict(), os.path.join(out, "ckpt.pt"))
dist.barrier()
dist.destroy_process_group()
"""


@dataclass
class TrainConfig:
    model_dir: str
    data_path: str
    out_dir: str
    steps: int = 60
    lr: float = 1e-4
    weight_decay: float = 0.01
    seq_len: int = 1024
    batch: int = 1
    grad_accum: int = 1
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.0
    precision: str = "auto"
    seed: int = 0
    targets: tuple[str, ...] = ()
    eval_path: str | None = None
    moe_targets_experts: bool = False
    target_effective_batch: int = 8
    save_every: int = 0
    allow_cpu_offload: bool = False
    offload_gpu_fraction: float = 0.55
    offload_cpu_gb: float = 24.0
    teacher_dir: str | None = None
    distill_alpha: float = 0.5
    distill_temperature: float = 2.0

    def as_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "targets": list(self.targets)}


@dataclass
class TrainResult:
    steps: int = 0
    losses: list[float] = field(default_factory=list)
    vram_peak_gb: float = 0.0
    tokens_seen: int = 0
    adapter_dir: str | None = None
    preflight: dict[str, Any] = field(default_factory=dict)


class Trainer:
    """QLoRA/LoRA training for arbitrary decoder models, driven by `tuner.profile`."""

    def __init__(self, cfg: TrainConfig, emit: Emit | None = None) -> None:
        self.cfg = cfg
        self.emit = emit or (lambda e: None)
        self.result = TrainResult()
        self._dist = DistInfo()
        self._teacher: Any = None

    # -- preflight ---------------------------------------------------------
    def preflight(self) -> dict[str, Any]:
        import torch

        from tuner.data import load_jsonl, validate
        from tuner.hardware import Plan, inventory, plan
        from tuner.profile import detect

        profile = detect(
            self.cfg.model_dir,
            moe_strategy="all_experts" if self.cfg.moe_targets_experts else "shared_attention",
        )
        profile.require_trainable()
        examples = load_jsonl(self.cfg.data_path)
        eval_examples = load_jsonl(self.cfg.eval_path) if self.cfg.eval_path else None
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.cfg.model_dir, trust_remote_code=False)
        encode = lambda text: tokenizer.encode(text, add_special_tokens=False)  # noqa: E731

        report = validate(
            examples,
            fmt="chat"
            if "messages" in examples[0]
            else ("qa" if "question" in examples[0] else "completion"),
            chat_template=profile.chat_template,
            encode=encode,
            eval_examples=eval_examples,
        )
        if report.blocked:
            raise ValueError(
                "dataset validation blocked training: "
                + "; ".join(f"line {i.line}: {i.message}" for i in report.issues if i.severity == "error")[
                    :800
                ]
            )

        hw = inventory()
        est = profile.estimate(seq_len=self.cfg.seq_len)
        try:
            chosen = plan(
                est,
                hw,
                target_effective_batch=self.cfg.target_effective_batch,
                allow_int4=True,
            )
        except ValueError as exc:
            if not self.cfg.allow_cpu_offload:
                raise ValueError(
                    f"{exc}\nRefusing to start. Re-run with --allow-cpu-offload to keep the model in "
                    "host RAM and stream what fits to the GPU (slow, but no silent OOM). Set "
                    "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True to reduce fragmentation."
                ) from exc
            full_gb = profile.params_b * 2
            chosen = Plan(
                strategy="cpu_offload",
                precision="bf16",
                per_device_batch=self.cfg.batch,
                grad_accum=self.cfg.grad_accum,
                world_size=hw.world_size,
                estimated_gb=full_gb,
                vram_utilisation=min(1.0, full_gb / hw.min_vram_gb),
                notes=("CPU offload: model does not fit in VRAM; expects to be slow",),
            )
        self._teacher = None
        if self.cfg.teacher_dir:
            from tuner.logit import ensure_logit_allowed, joint_fits, require_same_tokenizer

            ensure_logit_allowed(self.cfg.teacher_dir)
            require_same_tokenizer(self.cfg.model_dir, self.cfg.teacher_dir)
            est_teacher = _estimate_dir_gb(self.cfg.teacher_dir, bits=4)
            est_student = chosen.estimated_gb
            if not joint_fits(student_gb=est_student, teacher_gb=est_teacher, vram_gb=hw.min_vram_gb):
                raise ValueError(
                    f"teacher (~{est_teacher:.1f} GB at 4-bit) and student (~{est_student:.1f} GB) do not "
                    f"fit together on the smallest device ({hw.min_vram_gb:.1f} GB). Use response "
                    "distillation, a smaller teacher, or more GPUs."
                )

        assert_expert_offload_supported(chosen.strategy, self.cfg.moe_targets_experts)
        self._profile = profile
        self._tokenizer = tokenizer
        self._examples = examples
        self._hw = hw
        self._plan = chosen
        self.result.preflight = {
            "profile": profile.as_dict(),
            "plan": chosen.as_dict(),
            "dataset": report.as_dict(),
            "hardware": [d.as_dict() for d in hw.devices],
            "torch": torch.__version__,
        }
        return self.result.preflight

    # -- setup -------------------------------------------------------------
    def _load_model(self) -> Any:
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        plan = self._plan
        kwargs: dict[str, Any] = {"trust_remote_code": False, "low_cpu_mem_usage": True}
        if plan.strategy == "cpu_offload":
            kwargs["device_map"] = "auto"
            kwargs["dtype"] = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            if torch.cuda.is_available():
                # accelerate fills the GPU to the last byte and then OOMs on the next matmul:
                # keep headroom for activations instead of chasing the maximum.
                free_gb = torch.cuda.mem_get_info()[0] / 2**30
                budget = max(1.0, free_gb * self.cfg.offload_gpu_fraction)
                kwargs["max_memory"] = {0: f"{budget:.1f}GiB", "cpu": f"{self.cfg.offload_cpu_gb:.0f}GiB"}
            return self._wrap_lora(AutoModelForCausalLM.from_pretrained(self.cfg.model_dir, **kwargs))
        if plan.precision == "int4":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16),
                bnb_4bit_use_double_quant=True,
            )
            kwargs["device_map"] = {"": self._dist.local_rank}
        elif not torch.cuda.is_available():
            # CPU has no fp16 matmul path we can rely on
            kwargs["dtype"] = torch.float32
        else:
            kwargs["dtype"] = torch.bfloat16 if plan.precision == "bf16" else torch.float16
        model: Any = AutoModelForCausalLM.from_pretrained(self.cfg.model_dir, **kwargs)
        if plan.precision != "int4" and torch.cuda.is_available():
            model = model.to(f"cuda:{self._dist.local_rank}")
        return self._wrap_lora(model)

    def _wrap_lora(self, model: Any) -> Any:
        from peft import LoraConfig, get_peft_model

        targets = list(self.cfg.targets) or list(self._profile.lora_targets)
        params: list[str] = []
        if self.cfg.moe_targets_experts:
            targets = [t for t in targets if "experts." not in t]
            if self._profile.fused_expert_params:
                # fused expert tensors are reachable only through target_parameters
                params = list(self._profile.fused_expert_params)
            else:
                targets = targets + [t for t in self._profile.lora_targets if "experts." in t]
        lora = LoraConfig(
            r=self.cfg.rank,
            lora_alpha=self.cfg.alpha,
            lora_dropout=self.cfg.dropout,
            target_modules=targets,
            target_parameters=params or None,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora)
        if self.cfg.moe_targets_experts:
            attached = [n for n in model.state_dict() if "lora_" in n and "experts" in n]
            if not attached:
                raise RuntimeError(
                    "expert LoRA was requested but no expert module or parameter received an adapter "
                    "(target_modules and target_parameters both matched nothing). Refusing to report a "
                    "run that silently trained less than asked for."
                )
        model.config.use_cache = False
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        return model

    def _batches(self, epoch: int) -> list[list[dict[str, Any]]]:
        from tuner.data import encode_examples

        profile = self._profile
        examples = self._examples
        fmt = "chat" if "messages" in examples[0] else ("qa" if "question" in examples[0] else "completion")
        encode = lambda text: self._tokenizer.encode(text, add_special_tokens=False)  # noqa: E731
        encoded = encode_examples(examples, fmt=fmt, chat_template=profile.chat_template, encode=encode)
        order = epoch_order(len(encoded), self._dist.world_size, self._dist.rank, self.cfg.seed, epoch)
        pad = self._tokenizer.pad_token_id or self._tokenizer.eos_token_id or 0
        out: list[list[dict[str, Any]]] = []
        for start in range(0, len(order), self.cfg.batch):
            idx = order[start : start + self.cfg.batch]
            if not idx:
                continue
            out.append([encoded[i] for i in idx])
        self._pad_token_id = pad
        return out

    # -- training ----------------------------------------------------------
    def run(self) -> TrainResult:
        import torch

        self._dist = dist_init()
        _seed_everything(self.cfg.seed, self._dist.rank)
        model = self._load_model()
        if self._dist.world_size > 1:
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[self._dist.local_rank] if torch.cuda.is_available() else None,
                find_unused_parameters=False,
            )
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=self.cfg.lr, weight_decay=self.cfg.weight_decay)
        from tuner.data import collate

        total_micro = 0
        epoch = 0
        accum_counter = 0
        started = time.time()
        optimizer.zero_grad(set_to_none=True)
        model.train()
        while self.result.steps < self.cfg.steps:
            batches = self._batches(epoch)
            for batch in batches:
                tensors = collate(batch, self._pad_token_id)
                if self._plan.strategy == "cpu_offload":
                    device = model.get_input_embeddings().weight.device
                else:
                    device = f"cuda:{self._dist.local_rank}" if torch.cuda.is_available() else "cpu"
                tensors = {k: v.to(device) for k, v in tensors.items()}
                logits = model(**tensors).logits
                # shift: predict token t+1 from position t
                if self.cfg.teacher_dir:
                    from tuner.logit import distill_loss

                    if self._teacher is None:
                        from tuner.logit import LocalTeacher

                        teacher = LocalTeacher(self.cfg.teacher_dir)
                        teacher.load()
                        self._teacher = teacher
                    teacher_logits = self._teacher.logits(  # type: ignore[union-attr]
                        tensors["input_ids"], tensors["attention_mask"]
                    )
                    loss = distill_loss(
                        logits[:, :-1, :],
                        teacher_logits[:, :-1, :],
                        tensors["labels"][:, 1:],
                        alpha=self.cfg.distill_alpha,
                        temperature=self.cfg.distill_temperature,
                    )
                else:
                    loss = masked_cross_entropy(logits[:, :-1, :], tensors["labels"][:, 1:])
                (loss / self.cfg.grad_accum).backward()
                accum_counter += 1
                total_micro += 1
                self.result.tokens_seen += int(tensors["attention_mask"].sum())
                if accum_counter % self.cfg.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    self.result.steps += 1
                    self.result.losses.append(float(loss.detach()))
                    if torch.cuda.is_available():
                        peak = torch.cuda.max_memory_allocated() / 2**30
                        self.result.vram_peak_gb = max(self.result.vram_peak_gb, peak)
                    self.emit(
                        {
                            "step": self.result.steps - 1,
                            "loss": float(loss.detach()),
                            "lr": self.cfg.lr,
                            "tokens": self.result.tokens_seen,
                            "vram_peak_gb": round(self.result.vram_peak_gb, 2),
                            "elapsed_s": round(time.time() - started, 1),
                        }
                    )
                    if self.cfg.save_every and self.result.steps % self.cfg.save_every == 0:
                        self._save(model, partial=True)
                    if self.result.steps >= self.cfg.steps:
                        break
            epoch += 1
            if epoch > 10000:
                raise RuntimeError("data loop produced no steps; check batch/accum settings")
        self.result.adapter_dir = self._save(model)
        if self._dist.initialized:
            import torch.distributed as dist

            dist.barrier()
            dist.destroy_process_group()
        return self.result

    def _save(self, model: Any, partial: bool = False) -> str | None:
        if self._dist.rank != 0:
            return None
        from tuner.export import AdapterMeta

        suffix = "partial" if partial else "adapter"
        out = Path(self.cfg.out_dir) / suffix
        out.mkdir(parents=True, exist_ok=True)
        target = model.module if hasattr(model, "module") else model
        target.save_pretrained(str(out))
        AdapterMeta(
            base_hash=self._profile.base_hash,
            base_model=self.cfg.model_dir,
            rank=self.cfg.rank,
            alpha=self.cfg.alpha,
            targets=tuple(self.cfg.targets) or self._profile.lora_targets,
        ).write(out)
        (Path(self.cfg.out_dir) / "train_config.json").write_text(
            json.dumps(self.cfg.as_dict(), indent=2), encoding="utf-8"
        )
        (Path(self.cfg.out_dir) / "preflight.json").write_text(
            json.dumps(self.result.preflight, indent=2), encoding="utf-8"
        )
        return str(out)


def assert_expert_offload_supported(strategy: str, moe_targets_experts: bool) -> None:
    """LoRA on fused experts needs those tensors resident; offloading them breaks PEFT."""
    if strategy == "cpu_offload" and moe_targets_experts:
        raise ValueError(
            "moe_strategy=all_experts with --allow-cpu-offload is not supported: PEFT adapts fused "
            "expert parameters in place, and accelerator offload keeps them in host RAM, where the "
            "adapter forward fails. all_experts needs the expert tensors in VRAM (single device with "
            "enough memory, or FSDP over several). Use shared_attention for offloaded runs."
        )


def _estimate_dir_gb(model_dir: str, bits: int) -> float:
    """Rough size of a teacher from its safetensors index, without loading it."""
    import json
    from pathlib import Path

    d = Path(model_dir)
    index = d / "model.safetensors.index.json"
    if index.exists():
        total = json.loads(index.read_text()).get("metadata", {}).get("total_size", 0)
        return total * (bits / 16) / 2**30
    shards = list(d.glob("*.safetensors"))
    if shards:
        return sum(s.stat().st_size for s in shards) * (bits / 16) / 2**30
    return 0.0


def build_hardware_spec(vrams: Sequence[float], bf16: bool = True) -> dict[str, Any]:
    return {"gpus": [{"vram_gb": v, "bf16": bf16} for v in vrams]}
