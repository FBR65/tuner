"""Token-level (logit) distillation from a local teacher model.

Only for local teachers: an OpenAI-compatible API returns text, not logits, so asking it for a
KL target would silently produce garbage. The same-tokenizer rule is enforced with a content hash.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

GIB = 2**30


def ensure_logit_allowed(teacher_ref: str, model: str = "") -> None:
    ref = (teacher_ref or "").lower()
    if ref.startswith(("http://", "https://", "openai://")) or "api" in model.lower():
        raise ValueError(
            "logit distillation needs teacher logits, but an API teacher only returns text. "
            "Use a local teacher directory (--teacher /path/to/hf-model) or switch to "
            "--mode response with the API endpoint."
        )


def tokenizer_fingerprint(model_dir: str | Path) -> str:
    """Content hash of the tokenizer files: a mismatch means the KL target is meaningless."""
    d = Path(model_dir)
    h = hashlib.sha256()
    names = ("tokenizer.json", "vocab.json", "merges.txt", "special_tokens_map.json", "tokenizer_config.json")
    for name in names:
        p = d / name
        if p.exists():
            h.update(name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def require_same_tokenizer(student_dir: str | Path, teacher_dir: str | Path) -> str:
    a = tokenizer_fingerprint(student_dir)
    b = tokenizer_fingerprint(teacher_dir)
    if a != b:
        raise ValueError(
            f"student tokenizer {a} != teacher tokenizer {b}: logit distillation would compare "
            "different vocabularies. Use the same tokenizer family or switch to response distillation."
        )
    return a


def joint_fits(student_gb: float, teacher_gb: float, vram_gb: float, reserve_gb: float | None = None) -> bool:
    reserve = max(0.8, 0.08 * vram_gb) if reserve_gb is None else reserve_gb
    return student_gb + teacher_gb + reserve <= 0.9 * vram_gb


def distill_loss(
    student_logits: Any,
    teacher_logits: Any,
    labels: Any,
    alpha: float,
    temperature: float,
) -> Any:
    """L = alpha * CE + (1 - alpha) * T^2 * KL(teacher/T || student/T).

    Only positions with a real label (labels != -100) enter either term, so prompt tokens never
    contribute - the same rule as the plain SFT loss.
    """
    import torch
    import torch.nn.functional as F

    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if student_logits.shape != teacher_logits.shape:
        if student_logits.shape[:-1] == teacher_logits.shape[:-1]:
            raise ValueError(
                f"vocab mismatch: student {student_logits.shape[-1]} vs teacher {teacher_logits.shape[-1]}"
            )
        raise ValueError(
            f"student {tuple(student_logits.shape)} and teacher {tuple(teacher_logits.shape)} disagree"
        )
    if labels.dim() == 2 and student_logits.dim() == 3:
        student_logits = student_logits[:, -labels.shape[1] :, :]
        teacher_logits = teacher_logits[:, -labels.shape[1] :, :]

    s = student_logits.reshape(-1, student_logits.shape[-1])
    t = teacher_logits.reshape(-1, teacher_logits.shape[-1])
    flat = labels.reshape(-1)
    if s.shape[1] != t.shape[1]:
        raise ValueError(f"vocab mismatch: student {s.shape[1]} vs teacher {t.shape[1]}")
    if (flat != -100).sum() == 0:
        raise ValueError("no answer tokens after masking: distillation batch would be empty")

    keep = flat != -100
    ce = F.cross_entropy(s, flat, ignore_index=-100) if alpha > 0 else torch.zeros((), device=s.device)
    if alpha == 1.0:
        return alpha * ce
    s_t = torch.log_softmax(s[keep] / temperature, dim=-1)
    t_t = torch.log_softmax(t[keep].detach() / temperature, dim=-1)
    kl = torch.sum(t_t.exp() * (t_t - s_t), dim=-1).mean()
    return alpha * ce + (1 - alpha) * (temperature**2) * kl


class LocalTeacher:
    """Frozen, 4-bit teacher for logit distillation."""

    def __init__(self, model_dir: str, device_map: str | dict[str, int] = "auto") -> None:
        self.model_dir = model_dir
        self.device_map = device_map
        self.model: Any = None
        self.tokenizer: Any = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        kwargs: dict[str, Any] = {"device_map": self.device_map, "low_cpu_mem_usage": True}
        if torch.cuda.is_available():
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")
        else:
            kwargs["dtype"] = torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(self.model_dir, **kwargs)
        self.model.eval()

    def logits(self, input_ids: Any, attention_mask: Any) -> Any:
        import torch

        if self.model is None:
            self.load()
        with torch.no_grad():
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return out.logits

    def memory_gb(self) -> float:
        import torch

        if self.model is None or not torch.cuda.is_available():
            return 0.0
        return torch.cuda.max_memory_allocated() / GIB
