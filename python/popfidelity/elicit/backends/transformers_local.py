from __future__ import annotations

import math
import threading
from typing import Any

from ...questions import Question
from ..config import BackendConfig
from .base import Capabilities, NtpResult


class TransformersBackend:
    """A local Hugging Face causal language model: exact next-token probabilities and seeded
    sampling.
    """

    def __init__(self, config: BackendConfig) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.config = config
        self.torch = torch
        self.device = str(
            config.options.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        )
        dtype = config.options.get("dtype", "auto")
        self.tokenizer = AutoTokenizer.from_pretrained(config.model)
        self.model = AutoModelForCausalLM.from_pretrained(config.model, dtype=dtype).to(self.device)
        adapter = config.options.get("adapter")
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.lock = threading.Lock()

    def capabilities(self) -> Capabilities:
        """Full vocabulary probabilities and seeded sampling."""
        return Capabilities(
            logprobs=True, max_top_logprobs=-1, seed=True, temperature=True, transport="local"
        )

    def _first_ids(self, question: Question) -> list[int]:
        ids = [
            self.tokenizer.encode(token, add_special_tokens=False)[0] for token in question.tokens
        ]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{question.id}: two options share their first token")
        return ids

    def ntp(self, prompt: str, question: Question, *, seed: int | None) -> NtpResult:
        """Softmax over the whole vocabulary at the next position, read at each option's first
        token.
        """
        torch = self.torch
        encoded = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with self.lock, torch.no_grad():
            logits = self.model(**encoded).logits[0, -1].float()
        probabilities = torch.softmax(logits, dim=-1)
        values = [float(probabilities[index]) for index in self._first_ids(question)]
        mass = math.fsum(value for value in values if math.isfinite(value))
        if mass <= 0.0:
            return NtpResult(0.0, None)
        shares = {
            option.label: value / mass
            for option, value in zip(question.options, values, strict=True)
        }
        top = self.tokenizer.decode([int(torch.argmax(probabilities))])
        return NtpResult(mass, shares, top)

    def full_answer(
        self, prompt: str, *, seed: int | None, temperature: float | None, max_tokens: int
    ) -> str:
        """One completion sampled at `temperature` with the torch generator seeded per prompt."""
        torch = self.torch
        encoded = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with self.lock, torch.no_grad():
            if seed is not None:
                torch.manual_seed(seed)
            output = self.model.generate(
                **encoded,
                do_sample=temperature is not None and temperature > 0,
                temperature=temperature or 1.0,
                top_k=0,
                top_p=1.0,
                max_new_tokens=max_tokens,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        generated = output[0, encoded["input_ids"].shape[1] :]
        return str(self.tokenizer.decode(generated, skip_special_tokens=True))

    def describe(self) -> dict[str, Any]:
        """Backend identity for the run manifest."""
        return {
            "kind": "transformers",
            "model": self.config.model,
            "device": self.device,
            "adapter": self.config.options.get("adapter"),
        }
