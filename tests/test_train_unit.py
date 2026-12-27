import pytest
import torch

from tuner.train import epoch_order, masked_cross_entropy


def test_masked_loss_has_zero_gradient_on_prompt_tokens():
    torch.manual_seed(0)
    emb = torch.nn.Embedding(50, 8)
    head = torch.nn.Linear(8, 50)
    ids = torch.tensor([[3, 4, 5, 6]])
    labels = torch.tensor([[-100, -100, 6, 7]])
    hidden = emb(ids)
    logits = head(hidden)
    loss = masked_cross_entropy(logits, labels)
    loss.backward()
    grad = emb.weight.grad
    assert grad is not None
    assert grad[3].abs().sum() == 0 and grad[4].abs().sum() == 0
    assert grad[5].abs().sum() > 0 or grad[6].abs().sum() > 0


def test_masked_loss_all_masked_is_an_error_not_nan():
    logits = torch.randn(1, 3, 10)
    labels = torch.full((1, 3), -100)
    with pytest.raises(ValueError, match="no answer tokens"):
        masked_cross_entropy(logits, labels)


def test_epoch_order_covers_dataset_exactly_once():
    orders = [epoch_order(23, 4, r, seed=1, epoch=0) for r in range(4)]
    flat = [i for o in orders for i in o]
    assert sorted(flat) == list(range(23))
    assert len(flat) == len(set(flat))


def test_epoch_order_is_deterministic_and_epoch_dependent():
    a = epoch_order(100, 2, 0, seed=5, epoch=0)
    b = epoch_order(100, 2, 0, seed=5, epoch=0)
    c = epoch_order(100, 2, 0, seed=5, epoch=1)
    assert a == b and a != c


def test_grad_accum_step_count():
    from tuner.train import steps_per_epoch

    assert steps_per_epoch(100, 4, 2) == 13  # 25 micro-batches, 2 per update
    assert steps_per_epoch(8, 4, 1) == 2
    assert steps_per_epoch(1, 4, 4) == 1


def test_expert_offload_combination_is_refused():
    import pytest

    from tuner.train import assert_expert_offload_supported

    with pytest.raises(ValueError, match="all_experts|offload"):
        assert_expert_offload_supported("cpu_offload", moe_targets_experts=True)
    assert_expert_offload_supported("cpu_offload", moe_targets_experts=False)
    assert_expert_offload_supported("single", moe_targets_experts=True)
