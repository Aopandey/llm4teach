"""Thin wrapper around a local Hugging Face chat model (Qwen3) with the three calls we need.

  * sample(prompt, n)      -> n sampled answers           (soft teacher, "statistical" variant)
  * greedy(prompt)         -> one deterministic answer    (to get the CoT before scoring)
  * logprobs(prompt, conts)-> log P(continuation | prompt) (soft teacher, "logits" variant)
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Qwen3's recommended sampling settings for non-thinking mode (model card).
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}


class HFChatLLM:
    def __init__(self, model_id: str, load_in_4bit: bool = False, max_new_tokens: int = 256):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        quant = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
            if load_in_4bit
            else None
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="cuda", quantization_config=quant
        )
        self.model.eval()

    def chat_prompt(self, system: str, user: str) -> str:
        # enable_thinking=False: the paper's CoT is spelled out in the prompt itself, so we skip
        # Qwen3's long hidden <think> block (much faster, and closer to the paper's setup).
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    @torch.no_grad()
    def sample(self, prompt: str, n: int) -> list[str]:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **inputs, do_sample=True, num_return_sequences=n, max_new_tokens=self.max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id, **SAMPLING,
        )
        return self.tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    @torch.no_grad()
    def greedy(self, prompt: str) -> str:
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **inputs, do_sample=False, max_new_tokens=self.max_new_tokens, pad_token_id=self.tokenizer.eos_token_id,
            temperature=None, top_p=None, top_k=None,
        )
        return self.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    @torch.no_grad()
    def logprobs(self, prompt: str, continuations: list[str]) -> list[float]:
        """Sum of token log-probabilities of each continuation given the prompt."""
        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        scores = []
        for cont in continuations:
            cont_ids = self.tokenizer(cont, add_special_tokens=False)["input_ids"]
            ids = torch.tensor([prompt_ids + cont_ids], device=self.model.device)
            logits = self.model(ids).logits[0, len(prompt_ids) - 1:-1].float()
            logp = torch.log_softmax(logits, dim=-1)
            scores.append(logp[torch.arange(len(cont_ids)), torch.tensor(cont_ids, device=logp.device)].sum().item())
        return scores
