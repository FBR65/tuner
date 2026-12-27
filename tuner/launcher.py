"""Cluster topology, launch commands and distributed environment.

Multi-node is a first-class case: rank mapping, shared-filesystem probe, rendezvous endpoint and
elastic rescaling are all explicit, testable functions rather than assumptions.
"""

from __future__ import annotations

import os
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Node:
    host: str
    gpus: int
    bf16: bool = True
    role: str = "worker"


@dataclass(frozen=True)
class Cluster:
    nodes: tuple[Node, ...]
    master_port: int = 29511
    rendezvous: str = "c10d"
    allow_public_rdzv: bool = False
    elastic_restarts: int = 3
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def world_size(self) -> int:
        return sum(n.gpus for n in self.nodes)

    @property
    def gpus_per_node(self) -> int:
        counts = {n.gpus for n in self.nodes}
        return counts.pop() if len(counts) == 1 else -1

    @property
    def master(self) -> str:
        return self.nodes[0].host

    def rdzv_endpoint(self) -> str:
        return f"{self.master}:{self.master_port}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "nodes": [n.__dict__ for n in self.nodes],
            "world_size": self.world_size,
            "master_port": self.master_port,
            "rendezvous": self.rendezvous,
            "elastic_restarts": self.elastic_restarts,
        }


def rank_of(node_rank: int, local_rank: int, gpus_per_node: int) -> int:
    if gpus_per_node <= 0:
        raise ValueError("gpus_per_node must be positive")
    if not 0 <= local_rank < gpus_per_node:
        raise ValueError(f"local_rank {local_rank} outside [0, {gpus_per_node})")
    if node_rank < 0:
        raise ValueError("node_rank must be >= 0")
    return node_rank * gpus_per_node + local_rank


def load_cluster(path: str | Path) -> Cluster:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"cluster file not found: {p}")
    data = tomllib.loads(p.read_text(encoding="utf-8"))
    nodes = tuple(
        Node(
            host=str(n["host"]),
            gpus=int(n["gpus"]),
            bf16=bool(n.get("bf16", True)),
            role=str(n.get("role", "worker")),
        )
        for n in data.get("nodes", [])
    )
    if not nodes:
        raise ValueError(f"{p}: no [[nodes]] entries")
    return Cluster(
        nodes=nodes,
        master_port=int(data.get("master_port", 29511)),
        rendezvous=str(data.get("rendezvous", "c10d")),
        allow_public_rdzv=bool(data.get("allow_public_rdzv", False)),
        elastic_restarts=int(data.get("elastic_restarts", 3)),
        extra={k: v for k, v in data.items() if k not in {"nodes"}},
    )


def validate_cluster(cluster: Cluster) -> list[str]:
    errors: list[str] = []
    hosts = [n.host for n in cluster.nodes]
    dups = {h for h in hosts if hosts.count(h) > 1}
    for h in sorted(dups):
        errors.append(f"Host {h!r} ist doppelt in cluster.toml - jeder Node darf nur einmal auftreten.")
    for n in cluster.nodes:
        if n.gpus <= 0:
            errors.append(f"Node {n.host!r}: gpus muss > 0 sein, sonst hat sie keinen Rang.")
    if not 1 <= cluster.master_port <= 65535:
        errors.append(f"master_port {cluster.master_port} liegt nicht in 1..65535.")
    bf16_nodes = [n.host for n in cluster.nodes if not n.bf16]
    if bf16_nodes and len(bf16_nodes) != len(cluster.nodes):
        errors.append(
            "Gemischt bf16-fähige und nicht-bf16-fähige Nodes: "
            + ", ".join(bf16_nodes)
            + " koennen kein bf16. Precision wird global gesenkt (fp16), oder diese Nodes entfernen."
        )
    if cluster.gpus_per_node == -1:
        errors.append("Nodes haben unterschiedlich viele GPUs; Ranks waeren nicht eindeutig abbildbar.")
    if cluster.rendezvous not in {"c10d", "static"}:
        errors.append(f"Unbekannter Rendezvous-Backend {cluster.rendezvous!r} (c10d|static).")
    return errors


def torchrun_command(cluster: Cluster, module_args: Sequence[str]) -> list[str]:
    cmd = [
        "torchrun",
        f"--nnodes={len(cluster.nodes)}",
        f"--nproc-per-node={cluster.gpus_per_node}",
        f"--rdzv-backend={cluster.rendezvous}",
        f"--rdzv-endpoint={cluster.rdzv_endpoint()}",
        f"--max-restarts={cluster.elastic_restarts}",
        *module_args,
    ]
    return cmd


def slurm_command(cluster: Cluster, module_args: Sequence[str]) -> list[str]:
    return [
        "srun",
        f"--nodes={len(cluster.nodes)}",
        f"--ntasks={cluster.world_size}",
        f"--ntasks-per-node={cluster.gpus_per_node}",
        "--gpus-per-task=1",
        "--kill-on-bad-exit=1",
        *module_args,
    ]


def launch_command(cluster: Cluster, module_args: Sequence[str], mode: str = "torchrun") -> list[str]:
    if mode == "slurm":
        return slurm_command(cluster, module_args)
    return torchrun_command(cluster, module_args)


def effective_batch(per_device_batch: int, grad_accum: int, world_size: int) -> int:
    if min(per_device_batch, grad_accum, world_size) <= 0:
        raise ValueError("batch, accumulation and world size must be positive")
    return per_device_batch * grad_accum * world_size


def rescale_grad_accum(old_accum: int, new_world: int, per_device_batch: int, batch_eff: int) -> int:
    """Keep the effective batch constant after an elastic restart changed the node count."""
    span = per_device_batch * new_world
    if span <= 0:
        raise ValueError("per_device_batch and world size must be positive")
    if batch_eff % span != 0:
        raise ValueError(
            f"cannot keep effective batch {batch_eff} with per_device_batch={per_device_batch} and "
            f"world_size={new_world} (not divisible). Pass --allow-rescale to pick the nearest value "
            "or keep the node count fixed."
        )
    return batch_eff // span


def shared_fs_probe(
    run_dir: str | Path,
    run_id: str,
    nodes: Sequence[str],
    node_dirs: dict[str, str | Path] | None = None,
) -> list[str]:
    """Prove every node sees the same run directory, before spending GPU hours."""
    base = Path(run_dir)
    base.mkdir(parents=True, exist_ok=True)
    node_dirs = node_dirs or {}
    problems: list[str] = []
    token_file = base / f".run_token_{run_id}"
    token_file.write_text(run_id, encoding="utf-8")
    for node in nodes:
        view = Path(node_dirs.get(node, base))
        seen = view / f".run_token_{run_id}"
        if not seen.exists():
            problems.append(
                f"node {node} sees {view} but not the run token - the run directory is not shared. "
                "Use a shared filesystem or start the run on a single node."
            )
            continue
        if seen.read_text(encoding="utf-8") != run_id:
            problems.append(f"node {node} found a different run token - directory is shared but stale.")
            continue
        marker = view / f".node_{node}"
        try:
            marker.write_text(node, encoding="utf-8")
        except OSError as exc:
            problems.append(f"node {node} cannot write to {view}: {exc}")
    for node in nodes:
        view = Path(node_dirs.get(node, base))
        if not (view / f".node_{node}").exists():
            problems.append(f"node mark for {node} missing in {view} - write path differs per node.")
    return problems


@dataclass(frozen=True)
class DistEnv:
    rank: int
    local_rank: int
    world_size: int
    node_count: int
    local_world_size: int
    master_addr: str
    master_port: int
    launcher: str


def dist_env(env: dict[str, str] | None = None) -> DistEnv:
    e = env if env is not None else os.environ
    if "SLURM_NTASKS" in e:
        world = int(e["SLURM_NTASKS"])
        nodes = int(e.get("SLURM_NNODES", "1"))
        per_node = int(e.get("SLURM_NTASKS_PER_NODE", world // max(1, nodes)))
        local = int(e["SLURM_PROCID"]) % max(1, per_node)
        return DistEnv(
            rank=int(e["SLURM_PROCID"]),
            local_rank=local,
            world_size=world,
            node_count=nodes,
            local_world_size=per_node,
            master_addr=e.get("MASTER_ADDR", "127.0.0.1"),
            master_port=int(e.get("MASTER_PORT", "29511")),
            launcher="slurm",
        )
    world = int(e.get("WORLD_SIZE", "1"))
    local_world = int(e.get("LOCAL_WORLD_SIZE", str(world)))
    return DistEnv(
        rank=int(e.get("RANK", "0")),
        local_rank=int(e.get("LOCAL_RANK", "0")),
        world_size=world,
        node_count=max(1, world // max(1, local_world)),
        local_world_size=local_world,
        master_addr=e.get("MASTER_ADDR", "127.0.0.1"),
        master_port=int(e.get("MASTER_PORT", "29511")),
        launcher="torchrun" if world > 1 else "single",
    )
