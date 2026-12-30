"""Unified inference wrapper for base and somatic-LoRA models with token-entropy stats."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from somaticd.dataset import SYSTEM_PROMPT
from somaticd.telemetry import SomaticFrame


DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@dataclass
class GenerationResult:
    text: str
    mean_entropy: float
    max_entropy: float
    num_tokens: int
    latency_s: float
    adapter_active: bool


class SomaticBrain:
    """Loads a small causal LM and optional LoRA adapter, supporting live toggle."""

    def __init__(
        self,
        base_model: str = DEFAULT_BASE_MODEL,
        adapter_path: Optional[Path] = None,
        device: Optional[str] = None,
    ) -> None:
        self.base_model_name = base_model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            dtype=self.dtype,
        ).to(self.device)
        base.eval()

        self.has_adapter = False
        if adapter_path is not None and Path(adapter_path).exists():
            self.model = PeftModel.from_pretrained(base, str(adapter_path))
            self.model.eval()
            self.has_adapter = True
        else:
            self.model = base

    def generate(
        self,
        frame: SomaticFrame,
        use_adapter: bool = True,
        max_new_tokens: int = 58,
        temperature: float = 0.72,
        top_p: float = 0.90,
        repetition_penalty: float = 1.12,
        seed: Optional[int] = None,
    ) -> GenerationResult:
        """Generate first-person inner monologue from strictly raw telemetry."""
        if seed is not None:
            torch.manual_seed(seed)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": frame.to_raw_prompt()},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.device)
        prompt_len = inputs["input_ids"].shape[1]

        t0 = time.perf_counter()
        active_adapter = self.has_adapter and use_adapter

        def _run():
            with torch.no_grad():
                return self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=temperature > 0.0,
                    temperature=max(temperature, 1e-4) if temperature > 0.0 else None,
                    top_p=top_p if temperature > 0.0 else None,
                    repetition_penalty=repetition_penalty,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

        if self.has_adapter and not use_adapter:
            with self.model.disable_adapter():
                out = _run()
        else:
            out = _run()

        latency_s = time.perf_counter() - t0
        gen_ids = out.sequences[0][prompt_len:]
        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        # Keep clean 1-2 sentence utterance
        text = " ".join(raw_text.split())

        entropies = []
        for step_logits in out.scores:
            probs = torch.softmax(step_logits[0].float(), dim=-1)
            log_probs = torch.log(probs.clamp_min(1e-12))
            ent = -(probs * log_probs).sum().item()
            if math.isfinite(ent):
                entropies.append(ent)

        mean_ent = sum(entropies) / max(len(entropies), 1)
        max_ent = max(entropies) if entropies else 0.0
        return GenerationResult(
            text=text,
            mean_entropy=mean_ent,
            max_entropy=max_ent,
            num_tokens=int(gen_ids.numel()),
            latency_s=latency_s,
            adapter_active=active_adapter,
        )
