"""Hardware inventory and parallel plan selection.

No assumption about a specific machine: everything comes from an inventory (or an
explicit override for planning on another host), and fit is always checked per rank.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from typing import Any

GIB = 2**30


@dataclass(frozen=True)
class Device:
    name: str
    total_vram_gb: float
    free_vram_gb: float
    compute_capability: float
    bf16: bool
    backend: str = "cuda"

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "total_vram_gb": self.total_vram_gb,
            "free_vram_gb": self.free_vram_gb,
            "compute_capability": self.compute_capability,
            "bf16": self.bf16,
            "backend": self.backend,
        }


@dataclass(frozen=True)
class Hardware:
    devices: tuple[Device, ...]
    host_ram_gb: float = 32.0
    disk_free_gb: float = 100.0
    node_count: int = 1

    @property
    def world_size(self) -> int:
        return len(self.devices)

    @property
    def min_vram_gb(self) -> float:
        return min(d.total_vram_gb for d in self.devices)

    @property
    def bf16_all(self) -> bool:
        return all(d.bf16 for d in self.devices)

    def subset(self, indices: tuple[int, ...]) -> Hardware:
        return Hardware(
            devices=tuple(self.devices[i] for i in indices),
            host_ram_gb=self.host_ram_gb,
            disk_free_gb=self.disk_free_gb,
            node_count=self.node_count,
        )


@dataclass(frozen=True)
class ModelEstimate:
    params_b: float
    trainable_m: float
    seq_len: int
    hidden_size: int
    n_layers: int
    is_moe: bool = False
    quantizable: float = 1.0


@dataclass(frozen=True)
class Plan:
    strategy: str
    precision: str
    per_device_batch: int
    grad_accum: int
    world_size: int
    estimated_gb: float
    vram_utilisation: float
    notes: tuple[str, ...] = field(default_factory=tuple)
    planning_note: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "precision": self.precision,
            "per_device_batch": self.per_device_batch,
            "grad_accum": self.grad_accum,
            "world_size": self.world_size,
            "estimated_gb": round(self.estimated_gb, 2),
            "vram_utilisation": round(self.vram_utilisation, 3),
            "notes": list(self.notes),
            "planning_note": self.planning_note,
        }


def inventory(backend: str = "auto") -> Hardware:
    """Real hardware, or whatever is available. Never invents GPUs."""
    devices: list[Device] = []
    node_count = 1
    try:
        import torch

        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                free, total = torch.cuda.mem_get_info(i)
                devices.append(
                    Device(
                        name=props.name,
                        total_vram_gb=total / GIB,
                        free_vram_gb=free / GIB,
                        compute_capability=props.major + props.minor / 10,
                        bf16=props.major >= 8,
                        backend="cuda",
                    )
                )
            node_count = int(__import__("os").environ.get("WORLD_SIZE_NODES", "1"))
        elif torch.backends.mps.is_available():
            devices.append(Device("mps", 16.0, 16.0, 0.0, False, "mps"))
    except ImportError:
        pass
    if not devices:
        import os

        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GIB
        devices.append(Device("cpu", ram, ram, 0.0, False, "cpu"))
    return Hardware(
        devices=tuple(devices),
        host_ram_gb=_host_ram_gb(),
        disk_free_gb=shutil.disk_usage(".").free / GIB,
        node_count=node_count,
    )


def _host_ram_gb() -> float:
    import os

    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GIB
    except (ValueError, OSError):
        return 32.0


def hardware_from_spec(spec: dict[str, Any]) -> Hardware:
    """Plan for a machine you are not on (`--hardware plan.toml`)."""
    gpus = spec.get("gpus") or []
    devices = tuple(
        Device(
            name=str(g.get("name", f"planned{i}")),
            total_vram_gb=float(g["vram_gb"]),
            free_vram_gb=float(g.get("free_vram_gb", g["vram_gb"])),
            compute_capability=float(g.get("compute_capability", 8.0)),
            bf16=bool(g.get("bf16", True)),
            backend=str(g.get("backend", "cuda")),
        )
        for i, g in enumerate(gpus)
    )
    if not devices:
        raise ValueError("hardware spec needs at least one entry in [[gpus]]")
    return Hardware(
        devices=devices,
        host_ram_gb=float(spec.get("host_ram_gb", 64)),
        disk_free_gb=float(spec.get("disk_free_gb", 200)),
        node_count=int(spec.get("node_count", 1)),
    )


BYTES_PER_BILLION_WEIGHT = {4: 0.5, 8: 1.0, 16: 2.0, 32: 4.0}
ADAPTER_BYTES_PER_PARAM = 14  # bf16 grad (2) + fp32 master (4) + adam m,v (8)


def _weights_gb(params_b: float, bits: int, quantizable: float = 1.0) -> float:
    """Only the quantizable share actually shrinks when bits < 16."""
    if bits >= 16:
        return params_b * 1e9 * BYTES_PER_BILLION_WEIGHT[bits] / GIB
    share = min(1.0, max(0.0, quantizable))
    bytes_per_param = share * BYTES_PER_BILLION_WEIGHT[bits] + (1 - share) * BYTES_PER_BILLION_WEIGHT[16]
    return params_b * 1e9 * bytes_per_param / GIB


def _adapter_gb(trainable_m: float) -> float:
    return trainable_m * 1e6 * ADAPTER_BYTES_PER_PARAM / GIB


def _activations_gb(batch: int, est: ModelEstimate) -> float:
    return batch * est.seq_len * est.hidden_size * est.n_layers * 2 * 1.5 / GIB


def _reserve_gb(min_vram_gb: float) -> float:
    return max(0.8, 0.08 * min_vram_gb)


def _total_gb(est: ModelEstimate, bits: int, batch: int, shards: int, min_vram_gb: float) -> float:
    return (
        _weights_gb(est.params_b, bits, est.quantizable) / shards
        + _adapter_gb(est.trainable_m)
        + _activations_gb(batch, est)
        + _reserve_gb(min_vram_gb)
    )


def _desired_batch(target_effective_batch: int, world: int) -> int:
    return max(1, min(8, target_effective_batch // world))


def _pick_batch(
    est: ModelEstimate, bits: int, hw: Hardware, world: int, target: int, weight_shards: int = 1
) -> tuple[int, float] | None:
    limit = 0.9 * hw.min_vram_gb
    for batch in range(_desired_batch(target, world), 0, -1):
        total = _total_gb(est, bits, batch, weight_shards, hw.min_vram_gb)
        if total <= limit:
            return batch, total
    return None


def _grad_accum(per_device: int, world: int, target: int) -> int:
    span = per_device * world
    if target % span == 0:
        return target // span
    return max(1, -(-target // span))


def plan(
    est: ModelEstimate,
    hw: Hardware,
    *,
    devices: tuple[int, ...] | None = None,
    target_effective_batch: int = 16,
    allow_int4: bool = True,
    full_finetune: bool = False,
    allow_heterogeneous: bool = False,
) -> Plan:
    planning_note = None
    if devices is not None:
        hw = hw.subset(devices)
        planning_note = f"plan uses device subset {devices} of the available hardware"

    notes: list[str] = []
    if hw.world_size > 1 and not allow_heterogeneous:
        sizes = {round(d.total_vram_gb, 0) for d in hw.devices}
        if len(sizes) > 1:
            raise ValueError(
                "GPUs are not homogeneous (VRAM sizes: "
                + ", ".join(f"{d.name}={d.total_vram_gb:.0f}GB" for d in hw.devices)
                + "). DDP/FSDP over mixed sizes starves the smallest rank; "
                "limit the run to a homogeneous subset (devices=...) instead."
            )

    precision = "bf16" if hw.bf16_all else "fp16"
    world = hw.world_size

    def emit(strategy: str, prec: str, bits: int, shards: int, weight_shards: int = 1) -> Plan | None:
        picked = _pick_batch(est, bits, hw, shards, target_effective_batch, weight_shards)
        if picked is None:
            return None
        batch, total = picked
        return Plan(
            strategy=strategy,
            precision=prec,
            per_device_batch=batch,
            grad_accum=_grad_accum(batch, shards, target_effective_batch),
            world_size=shards,
            estimated_gb=total,
            vram_utilisation=total / hw.min_vram_gb,
            notes=tuple(notes),
            planning_note=planning_note,
        )

    if est.is_moe:
        notes.append("MoE: expert FFNs frozen by default (moe_strategy=shared_attention)")

    if full_finetune:
        full_bits = 16 if precision != "fp32" else 32
        shards = world
        full = _pick_batch(est, full_bits, hw, shards, target_effective_batch, weight_shards=shards)
        if full is not None:
            batch, total = full
            return Plan(
                "fsdp",
                precision,
                batch,
                _grad_accum(batch, shards, target_effective_batch),
                shards,
                total,
                total / hw.min_vram_gb,
                tuple(notes) + ("full fine-tuning: FSDP shards weights and gradients",),
                planning_note,
            )
        raise ValueError(
            f"full fine-tuning of {est.params_b:.1f}B needs ~{_weights_gb(est.params_b, full_bits):.1f} GB "
            f"of weights alone and does not fit across {world} device(s) of {hw.min_vram_gb:.0f} GB"
        )

    p = emit("single" if world == 1 else "ddp", precision, 16, world)
    if p is not None:
        return p

    if allow_int4:
        p = emit("ddp_qlora" if world > 1 else "single", "int4", 4, world)
        if p is not None:
            return Plan(**{**p.__dict__, "notes": p.notes + ("4-bit NF4 base weights (QLoRA)",)})

    p = emit("fsdp", precision, 16, world, weight_shards=world)
    if p is not None:
        return Plan(**{**p.__dict__, "notes": p.notes + ("FSDP shard across ranks",)})

    need = _total_gb(est, 4 if allow_int4 else 16, 1, 1, hw.min_vram_gb)
    hint = "" if allow_int4 else " Enable 4-bit (int4/bitsandbytes) or add GPUs."
    raise ValueError(
        f"model of {est.params_b:.1f}B at seq_len={est.seq_len} needs about {need:.1f} GB with the "
        f"least aggressive setting, but the smallest device has {hw.min_vram_gb:.1f} GB "
        f"({world} device(s), {hw.min_vram_gb * world:.1f} GB in total).{hint}"
    )
