"""distilgpt2 log p(" answer" | "<prompt>. Answer:") on the GPU, exactly as score_lm_gpu.py."""

from __future__ import annotations

import numpy as np

import config as K  # noqa: F401
from score_lm_gpu import MAX_ANS_TOK, score_pairs


class LM:
    def __init__(self, budget: int = 8192):
        import torch_directml
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.device = torch_directml.device()
        self.tok = AutoTokenizer.from_pretrained("distilgpt2", local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained("distilgpt2", local_files_only=True).eval().to(self.device)
        self.budget = budget
        self.cache: dict = {}  # (text, answer) -> (total, mean); keeps repeated evaluation runs cheap

    def score(self, text: str, answers: list[str]) -> np.ndarray:
        """[n, 2]: lm_total, lm_mean."""
        todo = [a for a in dict.fromkeys(answers) if (text, a) not in self.cache]
        if todo:
            for a, v in zip(todo, self._score(text, todo)):
                self.cache[(text, a)] = v
        return np.array([self.cache[(text, a)] for a in answers], np.float32).reshape(-1, 2)

    def _score(self, text: str, answers: list[str]) -> np.ndarray:
        ctx = self.tok.encode(f"{text.strip().rstrip('.?!')}. Answer:")
        ids = [x[:MAX_ANS_TOK] for x in self.tok([" " + a.strip() for a in answers])["input_ids"]]
        out = score_pairs(self.model, self.device, [ctx] * len(ids), ids, self.tok.eos_token_id, self.budget,
                          log_every=10**9)
        return np.column_stack([out[:, 0], out[:, 0] / out[:, 2]]).astype(np.float32)
