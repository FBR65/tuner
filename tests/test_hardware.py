import pytest

from tuner.hardware import Device, Hardware, ModelEstimate, plan


def hw(*vrams, bf16=True, host_ram_gb=64.0, disk_gb=500.0):
    return Hardware(
        devices=tuple(
            Device(
                name=f"gpu{i}",
                total_vram_gb=v,
                free_vram_gb=v,
                compute_capability=8.9 if bf16 else 7.5,
                bf16=bf16,
                backend="cuda",
            )
            for i, v in enumerate(vrams)
        ),
        host_ram_gb=host_ram_gb,
        disk_free_gb=disk_gb,
    )


def est(params_b=1.0, trainable_m=10.0, seq_len=1024, hidden=2048, layers=24, is_moe=False):
    return ModelEstimate(
        params_b=params_b,
        trainable_m=trainable_m,
        seq_len=seq_len,
        hidden_size=hidden,
        n_layers=layers,
        is_moe=is_moe,
    )


def test_world_size_and_min_vram():
    h = hw(8, 8, 24)
    assert h.world_size == 3
    assert h.min_vram_gb == 8
    assert h.bf16_all is True


def test_single_gpu_small_model_fits_in_bf16():
    p = plan(est(params_b=0.6, trainable_m=4), hw(8))
    assert p.strategy == "single"
    assert p.precision == "bf16"
    assert p.world_size == 1


def test_aggregate_vram_is_not_used_for_fit():
    """3B in bf16 braucht ~5.6 GB Gewichte; bei seq 4096 passt es auch mit batch=1 nicht in 8 GB,
    obwohl 2x8 GB in Summe 16 GB haetten. Also 4-bit, nicht 'passt schon'."""
    p = plan(est(params_b=3.0, trainable_m=20, seq_len=4096), hw(8, 8))
    assert p.strategy == "ddp_qlora"
    assert p.precision == "int4"
    assert p.per_device_batch >= 1


def test_70b_on_4x80_uses_qlora_and_fsdp_shards_only_when_int4_off():
    """QLoRA-DDP ist bei 70B auf 4x80 der Normalfall (4-bit Basis + Adapter pro Rank).
    FSDP kommt erst, wenn 4-bit ausgeschlossen ist - dann muessen die Gewichte wirklich sharden."""
    est70 = est(params_b=70.0, trainable_m=200, seq_len=2048, hidden=8192, layers=80)
    p = plan(est70, hw(80, 80, 80, 80))
    assert p.strategy == "ddp_qlora"
    f = plan(est70, hw(80, 80, 80, 80), allow_int4=False)
    assert f.strategy == "fsdp"
    assert any("shard" in n.lower() for n in f.notes)


def test_heterogeneous_gpus_refused_with_subset_suggestion():
    with pytest.raises(ValueError) as e:
        plan(est(), hw(8, 24))
    assert "homogen" in str(e.value).lower() or "subset" in str(e.value).lower()


def test_heterogeneous_allowed_when_single_device_used():
    p = plan(est(params_b=0.6, trainable_m=2), hw(8, 24), devices=(1,))
    assert p.planning_note


def test_precision_follows_weakest_device():
    p = plan(est(params_b=0.6, trainable_m=2), hw(24, 24, bf16=False))
    assert p.precision == "fp16"


def test_effective_batch_is_invariant_across_world_sizes():
    batches = []
    for n in (1, 2, 4, 8):
        p = plan(est(params_b=0.6, trainable_m=2), hw(*([80] * n)), target_effective_batch=32)
        batches.append(p.per_device_batch * p.grad_accum * p.world_size)
    assert len(set(batches)) == 1
    assert batches[0] == 32


def test_model_too_large_even_with_fsdp_is_refused_with_number():
    with pytest.raises(ValueError) as e:
        plan(est(params_b=400.0, trainable_m=1000, seq_len=8192, hidden=16384, layers=96), hw(8, 8))
    msg = str(e.value)
    assert "GB" in msg


def test_without_int4_oversized_model_is_refused_with_number():
    """FSDP auf einem Gerät ist kein Weg: 7B bf16 = ~13 GB, also klarer Fehler mit Zahl."""
    with pytest.raises(ValueError) as e:
        plan(est(params_b=7.0, trainable_m=20), hw(8), allow_int4=False)
    msg = str(e.value)
    assert "GB" in msg and ("int4" in msg or "4-bit" in msg)


def test_plan_reports_smallest_device_margin():
    p = plan(est(params_b=0.6, trainable_m=4), hw(8))
    assert 0.0 < p.vram_utilisation <= 1.0
    assert p.estimated_gb > 0


def test_fused_experts_cannot_be_quantized():
    """OLMoE-style fused experts stay bf16, so 4-bit must not be sold as a fit."""
    moe = est(params_b=7.0, trainable_m=10, seq_len=256, hidden=2048, layers=16, is_moe=True)
    moe = ModelEstimate(**{**moe.__dict__, "quantizable": 0.02})
    with pytest.raises(ValueError) as e:
        plan(moe, hw(8))
    msg = str(e.value)
    assert "GB" in msg
    p = plan(moe, hw(24, 24))
    assert p.precision in {"int4", "bf16", "fp16"}
    assert p.world_size == 2


def test_quantizable_fraction_reaches_the_planner():
    full = plan(est(params_b=7.0, trainable_m=10, seq_len=256, hidden=2048, layers=16), hw(8))
    assert full.precision == "int4"
    assert full.estimated_gb < 6
