import sys
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tuner.launcher import (
    Cluster,
    Node,
    effective_batch,
    load_cluster,
    rank_of,
    rescale_grad_accum,
    shared_fs_probe,
    slurm_command,
    torchrun_command,
    validate_cluster,
)


def cluster(n=2, gpus=8, bf16=True, host="node"):
    return Cluster(
        nodes=tuple(Node(host=f"{host}{i}", gpus=gpus, bf16=bf16) for i in range(n)),
        master_port=29511,
    )


@given(
    st.integers(min_value=0, max_value=7),
    st.integers(min_value=0, max_value=7),
    st.integers(min_value=1, max_value=8),
)
@settings(max_examples=100, deadline=None)
def test_rank_of_is_bijective(node_rank, local_rank, gpus):
    if local_rank >= gpus:
        return
    r = rank_of(node_rank, local_rank, gpus)
    assert 0 <= r < node_rank * gpus + gpus
    assert r == node_rank * gpus + local_rank


def test_rank_mapping_for_3x4():
    ranks = [rank_of(n, l, 4) for n in range(3) for l in range(4)]
    assert ranks == list(range(12))


def test_world_size_is_sum_of_gpus():
    c = cluster(3, 4)
    assert c.world_size == 12
    assert c.gpus_per_node == 4


def test_valid_cluster_has_no_errors():
    assert validate_cluster(cluster()) == []


def test_duplicate_host_is_error():
    c = Cluster(nodes=(Node("a", 8, True), Node("a", 8, True)), master_port=29511)
    assert any("doppelt" in e.lower() or "duplicate" in e.lower() for e in validate_cluster(c))


def test_zero_gpus_is_error():
    c = cluster(1)
    c = Cluster(nodes=(Node("a", 0, True),), master_port=29511)
    assert any("gpu" in e.lower() for e in validate_cluster(c))


def test_mixed_bf16_is_error_and_names_node():
    c = Cluster(nodes=(Node("a", 8, True), Node("b", 8, False)), master_port=29511)
    errs = validate_cluster(c)
    assert any("b" in e for e in errs)


def test_invalid_port_is_error():
    c = Cluster(nodes=(Node("a", 8, True),), master_port=0)
    assert validate_cluster(c)


def test_missing_cluster_file(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_cluster(tmp_path / "nope.toml")


def test_load_cluster_toml(tmp_path: Path):
    p = tmp_path / "cluster.toml"
    p.write_text(
        """
master_port = 29511
[[nodes]]
host = "a"
gpus = 8
[[nodes]]
host = "b"
gpus = 8
"""
    )
    c = load_cluster(p)
    assert c.world_size == 16


def test_torchrun_command_contains_topology():
    cmd = torchrun_command(cluster(2, 8), ["-m", "tuner.train"])
    joined = " ".join(cmd)
    assert cmd[0].endswith("torchrun") or cmd[0] == "torchrun"
    assert "--nnodes" in joined and "2" in joined
    assert "--rdzv-endpoint=node0:29511" in joined
    assert "--nproc-per-node" in joined or "--nproc_per_node" in joined
    assert joined.endswith("-m tuner.train")


def test_slurm_command_is_a_single_srun(tmp_path):
    cmd = slurm_command(cluster(4, 8), ["-m", "tuner.train"])
    assert cmd[0] == "srun"
    joined = " ".join(cmd)
    assert joined.count("srun") == 1
    assert "--nodes=4" in joined or "-N 4" in joined
    assert "tuner.train" in joined


def test_effective_batch_math():
    assert effective_batch(2, 4, 8) == 64


def test_rescale_keeps_effective_batch_constant():
    before = effective_batch(2, 4, 4)
    after = effective_batch(2, rescale_grad_accum(4, 3, 2, before), 3)
    assert before == 64 and after == 64


def test_rescale_rejects_non_divisible_without_flag():
    with pytest.raises(ValueError):
        rescale_grad_accum(2, 3, 2, 7)


def test_shared_fs_probe_passes_on_shared_dir(tmp_path):
    assert shared_fs_probe(tmp_path, "run1", ["node0", "node1"]) == []


def test_shared_fs_probe_fails_when_node_cannot_see_dir(tmp_path):
    other = tmp_path / "elsewhere"
    assert shared_fs_probe(tmp_path, "run1", ["node0", "node1"], node_dirs={"node1": other})
    problems = shared_fs_probe(tmp_path, "run1", ["node0", "node1"], node_dirs={"node1": other})
    assert any("node1" in p for p in problems)


def test_launcher_env_is_read_from_slurm(monkeypatch):
    from tuner.launcher import dist_env

    monkeypatch.setenv("SLURM_NNODES", "4")
    monkeypatch.setenv("SLURM_NODEID", "2")
    monkeypatch.setenv("SLURM_PROCID", "17")
    monkeypatch.setenv("SLURM_NTASKS", "32")
    e = dist_env()
    assert e.world_size == 32 and e.rank == 17 and e.local_rank == 1 and e.node_count == 4
