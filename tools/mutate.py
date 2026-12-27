#!/usr/bin/env python
"""Manual mutation testing: 6 plausible bugs, each must be killed by a named test.

A survivor means the test would not have caught the bug, i.e. the suite is blinder than claimed.
Restores every file from git afterwards, so the tree is byte-identical to HEAD.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MUTANTS = [
    (
        "masking: prompt tokens stop being masked",
        "tuner/data.py",
        '"labels": [-100] * len(prompt_ids) + answer_ids,',
        '"labels": prompt_ids + answer_ids,',
        "tests/test_data.py::test_chat_render_masks_prompt_only",
    ),
    (
        "padding: collate pads to a fixed 2048 instead of the batch maximum",
        "tuner/data.py",
        'max_len = max(len(s["input_ids"]) for s in samples)',
        "max_len = 2048",
        "tests/test_data.py::test_collate_pads_to_batch_max_not_global",
    ),
    (
        "targets: lm_head becomes a LoRA target",
        "tuner/profile.py",
        'EXCLUDE_PARTS = ("embed", "lm_head"',
        'EXCLUDE_PARTS = ("embed"',
        "tests/test_profile.py::test_qwen_targets_from_real_weight_names",
    ),
    (
        "scaling: merge forgets alpha/rank",
        "tuner/export.py",
        "return base + (alpha / rank) * (b @ a)",
        "return base + (b @ a)",
        "tests/test_export.py::test_merge_matches_definition",
    ),
    (
        "guard: DDP divides weights by world_size (the aggregate-VRAM bug)",
        "tuner/hardware.py",
        'p = emit("single" if world == 1 else "ddp", precision, 16, world)',
        'p = emit("single" if world == 1 else "ddp", precision, 16, world, weight_shards=world)',
        "tests/test_hardware.py::test_aggregate_vram_is_not_used_for_fit",
    ),
    (
        "distill: KL ignores the answer mask",
        "tuner/logit.py",
        "    s_t = torch.log_softmax(s[keep] / temperature, dim=-1)",
        "    s_t = torch.log_softmax(s / temperature, dim=-1)",
        "tests/test_logit.py::test_masked_positions_contribute_no_gradient",
    ),
    (
        "distill: T^2 scaling dropped",
        "tuner/logit.py",
        "return alpha * ce + (1 - alpha) * (temperature**2) * kl",
        "return alpha * ce + (1 - alpha) * kl",
        "tests/test_logit.py::test_temperature_squared_scaling_grows_the_kl_term",
    ),
    (
        "fused experts: target_parameters dropped (silent attention-only adapter)",
        "tuner/train.py",
        "            target_parameters=params or None,",
        "            target_parameters=None,",
        "tests/test_trainer_integration.py::test_moe_training_targets_experts_when_asked",
    ),
    (
        "offload guard: all_experts on CPU offload allowed again",
        "tuner/train.py",
        '    if strategy == "cpu_offload" and moe_targets_experts:',
        "    if False:",
        "tests/test_train_unit.py::test_expert_offload_combination_is_refused",
    ),
    (
        "dataset: grounding check removed (hallucinated answers get in)",
        "tuner/dataset.py",
        "                if not grounded:",
        "                if False:",
        "tests/test_dataset.py::test_from_docs_drops_ungrounded_and_filters_by_judge",
    ),
    (
        "dataset: split puts every row in train (silent eval on training data)",
        "tuner/dataset.py",
        "    n_eval = max(1, math.floor(len(ordered) * eval_ratio)) if len(ordered) > 1 else 0",
        "    n_eval = 0",
        "tests/test_dataset.py::test_split_is_deterministic_and_leakage_free",
    ),
    (
        "sampler: rank stride ignored, every rank sees the whole dataset",
        "tuner/train.py",
        "return order[rank::world_size]",
        "return order",
        "tests/test_train_unit.py::test_epoch_order_covers_dataset_exactly_once",
    ),
]


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def main() -> int:
    dirty = run(["git", "status", "--porcelain"]).stdout.strip()
    if dirty:
        print("working tree must be clean before mutation testing:\n" + dirty, file=sys.stderr)
        return 2
    survivors = 0
    for name, path, old, new, test in MUTANTS:
        target = ROOT / path
        original = target.read_text()
        if original.count(old) != 1:
            print(
                f"[MUTANT INVALID] {name}: pattern found {original.count(old)}x, expected 1", file=sys.stderr
            )
            survivors += 1
            continue
        target.write_text(original.replace(old, new))
        try:
            proc = run([sys.executable, "-m", "pytest", "-x", "-q", test])
        finally:
            target.write_text(original)
        if proc.returncode == 0:
            survivors += 1
            print(f"[SURVIVED] {name}  -> {test}")
        else:
            reason = next(
                (ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("E ")),
                "failed",
            )
            print(f"[KILLED]   {name}  -> {test}  ({reason[:90]})")
    print(f"\n{len(MUTANTS) - survivors}/{len(MUTANTS)} mutants killed")
    check = run(["git", "status", "--porcelain"]).stdout.strip()
    if check:
        print("tree not restored:\n" + check, file=sys.stderr)
        return 2
    return 1 if survivors else 0


if __name__ == "__main__":
    raise SystemExit(main())
