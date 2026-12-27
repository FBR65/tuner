import pytest
import torch

from tuner.logit import (
    distill_loss,
    ensure_logit_allowed,
    joint_fits,
    tokenizer_fingerprint,
)


def test_distill_loss_matches_hand_calculation():
    torch.manual_seed(0)
    student = torch.randn(2, 4, 5)
    teacher = torch.randn(2, 4, 5)
    labels = torch.tensor([[-100, 1, 2, -100], [0, -100, 3, 4]])
    alpha, T = 0.3, 2.0

    ce = torch.nn.functional.cross_entropy(student.reshape(-1, 5), labels.reshape(-1), ignore_index=-100)
    mask = labels.reshape(-1) != -100
    s = torch.log_softmax(student.reshape(-1, 5)[mask] / T, dim=-1)
    t = torch.log_softmax(teacher.reshape(-1, 5)[mask] / T, dim=-1)
    kl = torch.sum(t.exp() * (t - s), dim=-1).mean()
    expected = alpha * ce + (1 - alpha) * T * T * kl

    got = distill_loss(student, teacher, labels, alpha=alpha, temperature=T)
    assert torch.allclose(got, expected, atol=1e-5)


def test_alpha_one_is_pure_cross_entropy():
    student = torch.randn(1, 3, 6)
    teacher = torch.randn(1, 3, 6)
    labels = torch.tensor([[-100, 2, 5]])
    ce = torch.nn.functional.cross_entropy(student.reshape(-1, 6), labels.reshape(-1), ignore_index=-100)
    assert torch.allclose(distill_loss(student, teacher, labels, alpha=1.0, temperature=3.0), ce)


def test_alpha_zero_is_pure_kl():
    student = torch.randn(1, 3, 6, requires_grad=True)
    teacher = torch.randn(1, 3, 6)
    labels = torch.tensor([[-100, 2, 5]])
    loss = distill_loss(student, teacher, labels, alpha=0.0, temperature=2.0)
    assert torch.isfinite(loss) and loss.item() >= -1e-6


def test_temperature_squared_scaling_grows_the_kl_term():
    """Controlled case: uniform student, sharply peaked teacher -> T^2 * KL grows with T."""
    student = torch.zeros(1, 2, 8)
    teacher = torch.full((1, 2, 8), -10.0)
    teacher[..., 0] = 10.0
    labels = torch.tensor([[1, 2]])
    cold = distill_loss(student, teacher, labels, alpha=0.0, temperature=1.0)
    warm = distill_loss(student, teacher, labels, alpha=0.0, temperature=4.0)
    assert warm > cold
    assert torch.isclose(warm / cold, torch.tensor(16.0), rtol=0.2)


def test_masked_positions_contribute_no_gradient():
    student = torch.randn(1, 4, 5, requires_grad=True)
    teacher = torch.randn(1, 4, 5)
    labels = torch.tensor([[-100, -100, 1, 2]])
    distill_loss(student, teacher, labels, alpha=0.0, temperature=1.0).backward()
    assert student.grad[0, :2].abs().sum() == 0
    assert student.grad[0, 2:].abs().sum() > 0


def test_vocab_mismatch_is_rejected():
    student = torch.randn(1, 3, 5)
    teacher = torch.randn(1, 3, 7)
    with pytest.raises(ValueError, match="vocab"):
        distill_loss(student, teacher, torch.tensor([[1, 2, 3]]), alpha=0.5, temperature=1.0)


def test_alpha_out_of_range_is_rejected():
    student = torch.randn(1, 2, 4)
    with pytest.raises(ValueError, match="alpha"):
        distill_loss(student, student, torch.tensor([[1, 2]]), alpha=1.5, temperature=1.0)


def test_temperature_must_be_positive():
    student = torch.randn(1, 2, 4)
    with pytest.raises(ValueError, match="temperature"):
        distill_loss(student, student, torch.tensor([[1, 2]]), alpha=0.5, temperature=0)


def test_api_teacher_cannot_do_logits():
    with pytest.raises(ValueError, match="local|logits|API"):
        ensure_logit_allowed("https://api.example.com/v1", "model-x")


def test_local_teacher_is_allowed(tmp_path):
    ensure_logit_allowed(str(tmp_path), "ignored")


def test_tokenizer_fingerprint_is_content_based(tmp_path):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    d = tmp_path / "tok"
    tok.save_pretrained(d)
    f1 = tokenizer_fingerprint(d)
    assert f1 == tokenizer_fingerprint(d) and len(f1) == 16
    (d / "tokenizer.json").write_text('{"changed": true}')
    assert tokenizer_fingerprint(d) != f1


def test_joint_fits_rejects_teacher_that_cannot_share_the_gpu():
    assert joint_fits(student_gb=3.0, teacher_gb=1.0, vram_gb=8.0)
    assert not joint_fits(student_gb=5.0, teacher_gb=3.0, vram_gb=8.0)
