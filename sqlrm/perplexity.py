"""Perplexity-based scoring as a secondary signal.

A local code model (Qwen2.5-Coder-1.5B-Instruct, Apache-2.0, ungated) reads the same prompt
the generator sees (instructions, schema, business rules, question) and scores each
candidate by the mean log-probability of its SQL tokens. Higher means the query is more
"expected" given the question, i.e. lower perplexity. The Claude API returns no token
probabilities, which is why a local model is needed.
"""
from __future__ import annotations

import os
from typing import Sequence

from .guardrails import canonicalize

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


class PerplexityScorer:
    name = "perplexity (Qwen2.5-Coder-1.5B)"

    def __init__(self, model: str = MODEL, device=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .agent import GENERATOR_INSTRUCTIONS
        from .schema import schema_prompt
        from .scorers import pick_device

        self.torch = torch
        self.device = device or pick_device()
        dtype = torch.bfloat16 if self.device.type in ("mps", "cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, dtype=dtype).to(self.device).eval()
        self.system = GENERATOR_INSTRUCTIONS + "\n\n" + schema_prompt()
        self._prefix: dict[str, list[int]] = {}

    def _prefix_ids(self, question: str) -> list[int]:
        if question not in self._prefix:
            text = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": self.system}, {"role": "user", "content": question}],
                tokenize=False, add_generation_prompt=True)
            self._prefix[question] = self.tokenizer(text + "```sql\n", add_special_tokens=False)["input_ids"]
        return self._prefix[question]

    def score(self, question: str, sqls: Sequence[str]) -> list[float]:
        torch = self.torch
        prefix = self._prefix_ids(question)
        out = []
        for sql in sqls:
            ids = self.tokenizer(canonicalize(sql), add_special_tokens=False)["input_ids"]
            if not ids:
                out.append(float("-inf"))
                continue
            x = torch.tensor([prefix + ids], device=self.device)
            with torch.no_grad():
                # logits for the last len(ids)+1 positions; position i predicts token i+1
                logits = self.model(input_ids=x, logits_to_keep=len(ids) + 1).logits[0, :-1].float()
            logp = torch.log_softmax(logits, dim=-1)
            target = torch.tensor(ids, device=self.device)
            out.append(float(logp.gather(1, target[:, None]).mean()))
        return out
