"""v7: re-score the Hangul ranker's top-5 candidates with a pretrained LLM.

Only rows where the ranker is unsure (top-1 probability within its top 5 below
CONFIDENCE) are sent to the LLM; on the rest the ranker answer stands. In
vessel-grouped CV this gating kept the full accuracy while calling the LLM on
about a quarter of the Hangul rows.

The LLM is Qwen2.5-7B-Instruct (Apache-2.0, public general-purpose weights),
stored 4-bit in model/llm/ because the evaluation server has no internet. Each
row is scored on its own (its five candidate names in one batch), so
predictions do not depend on other rows.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

CONFIDENCE = 0.99      # call the LLM when the ranker's top-1 probability is below this
LLM_WEIGHT = 1.0       # final score = ranker log-softmax + LLM_WEIGHT * mean token log-prob

# Few-shot examples taken from train.csv
FEW_SHOT = [
    ("모닝쿠리어", "Morning Courier"),
    ("글로비스 세이프티", "Glovis Safety"),
    ("돈카를로스", "Don Carlos"),
    ("우양 댄디", "Wooyang Dandy"),
    ("제7하나", "No. 7 Hana"),
    ("다리야 샨", "Darya Shaan"),
]
HEADER = "Korean transliterations of ship names and the ship's official English name.\n\n"


def prompt_for(query: str) -> str:
    shots = "".join(f"Korean: {ko}\nEnglish: {en}\n\n" for ko, en in FEW_SHOT)
    return f"{HEADER}{shots}Korean: {query}\nEnglish:"


def log_softmax(values) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    return v - (v.max() + math.log(np.exp(v - v.max()).sum()))


class LLMReranker:
    def __init__(self, model_dir: Path) -> None:
        self.model_dir = Path(model_dir)
        self.model = self.tokenizer = None
        self.failed = False
        self.calls = 0

    def _load(self) -> bool:
        if self.model is not None or self.failed:
            return not self.failed
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            if not torch.cuda.is_available():
                raise RuntimeError("no GPU")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_dir, device_map={"": 0})
            self.model.eval()
        except Exception as error:   # fall back to the ranker rather than fail the run
            print(f"LLM unavailable, using the ranker only: {type(error).__name__}: {error}")
            self.failed = True
        return not self.failed

    def _score(self, query: str, names: list[str]) -> list[float]:
        import torch
        tok, model = self.tokenizer, self.model
        prefix = tok(prompt_for(query), add_special_tokens=False)["input_ids"]
        seqs, spans = [], []
        for name in names:
            cont = tok(" " + name, add_special_tokens=False)["input_ids"]
            seqs.append(prefix + cont)
            spans.append((len(prefix), len(prefix) + len(cont)))
        width = max(len(s) for s in seqs)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device=model.device)
        mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=model.device)
        with torch.no_grad():
            logprobs = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits.float(), dim=-1)
        out = []
        for b, (start, end) in enumerate(spans):
            targets = ids[b, start:end]
            out.append(float(logprobs[b, start - 1:end - 1].gather(1, targets[:, None]).mean()))
        return out

    def choose(self, query: str, ids: list[str], names: list[str], ranker_scores) -> str:
        """The ranker's answer, or the LLM-combined answer when the ranker is unsure."""
        ranker = log_softmax(ranker_scores)
        if math.exp(ranker.max()) >= CONFIDENCE or len(ids) < 2 or not self._load():
            return ids[int(np.argmax(ranker))]
        self.calls += 1
        combined = ranker + LLM_WEIGHT * np.asarray(self._score(query, names))
        return ids[int(np.argmax(combined))]
