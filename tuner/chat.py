"""Ask the base model or a trained adapter - the "before and after" half of the UI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SYSTEM = ""


def build_messages(user_text: str, system: str | None = None) -> list[dict[str, str]]:
    msgs = [{"role": "user", "content": user_text}]
    if system:
        msgs.insert(0, {"role": "system", "content": system})
    return msgs


def render_prompt(tokenizer: Any, user_text: str, system: str | None = None) -> str:
    """Use the model's own chat template; never invent one."""
    messages = build_messages(user_text, system)
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return user_text


@dataclass
class ChatSession:
    model_dir: str
    adapter: str | None = None
    precision: str = "auto"
    max_new_tokens: int = 128

    def __post_init__(self) -> None:
        self._model: Any = None
        self._tokenizer: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
        use_int4 = self.precision == "int4"
        if use_int4:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4")
            kwargs["device_map"] = {"": 0}
        elif self.precision in {"bf16", "auto"} and torch.cuda.is_available():
            kwargs["dtype"] = torch.bfloat16
        model: Any = AutoModelForCausalLM.from_pretrained(self.model_dir, **kwargs)
        if not use_int4:
            model = model.to("cuda" if torch.cuda.is_available() else "cpu")
        if self.adapter:
            from tuner.export import AdapterMeta
            from tuner.profile import detect

            AdapterMeta.ensure_compatible(self.adapter, detect(self.model_dir).base_hash)
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter)
        model.eval()
        self._model = model

    def ask(self, text: str, max_new_tokens: int | None = None, system: str | None = None) -> str:
        import torch

        self._load()
        prompt = render_prompt(self._tokenizer, text, system)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        stop_ids = {self._tokenizer.eos_token_id}
        for token in ("<|im_end|>", "<|end_of_text|>", "<|eot_id|>"):
            tid = self._tokenizer.convert_tokens_to_ids(token)
            if isinstance(tid, int) and tid >= 0:
                stop_ids.add(tid)
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
                # chat templates end turns with their own marker, not with eos_token
                eos_token_id=sorted(i for i in stop_ids if isinstance(i, int)),
            )
        new_tokens = out[0][inputs["input_ids"].shape[1] :]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
