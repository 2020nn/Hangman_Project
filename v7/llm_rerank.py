"""v7 experiment: re-score the Hangul ranker's top-5 candidates with a pretrained LLM.

For each Hangul record the LLM sees a few Korean -> English vessel-name examples
from train.csv, then the record's Korean name. Each candidate's English name is
scored by its mean token log-probability as the continuation. The LLM score is
combined with the ranker score and accuracy is reported for several weights.

Usage (Colab GPU):
    python v7/llm_rerank.py --model Qwen/Qwen2.5-1.5B-Instruct \
        --data v7/colab_data --out v7/results
Optional: --limit 50 (quick run), --load-4bit (needs bitsandbytes; for 7B models on a T4).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Few-shot examples from train.csv (their vessels are excluded from scoring).
FEW_SHOT = [
    ("모닝쿠리어", "Morning Courier"),
    ("글로비스 세이프티", "Glovis Safety"),
    ("돈카를로스", "Don Carlos"),
    ("우양 댄디", "Wooyang Dandy"),
    ("제7하나", "No. 7 Hana"),
    ("다리야 샨", "Darya Shaan"),
]
HEADER = "Korean transliterations of ship names and the ship's official English name.\n\n"
WEIGHTS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, "llm_only")


def prompt_for(query: str) -> str:
    shots = "".join(f"Korean: {ko}\nEnglish: {en}\n\n" for ko, en in FEW_SHOT)
    return f"{HEADER}{shots}Korean: {query}\nEnglish:"


def load(model_name: str, load_4bit: bool):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    kwargs = {"dtype": torch.float16 if torch.cuda.is_available() else torch.float32}
    if load_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if not load_4bit:
        model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    return tokenizer, model


@torch.no_grad()
def score_row(tokenizer, model, query: str, names: list[str]) -> list[float]:
    """Mean log-probability of each candidate name as the continuation of the prompt."""
    prefix = tokenizer(prompt_for(query), add_special_tokens=False)["input_ids"]
    seqs, spans = [], []
    for name in names:
        cont = tokenizer(" " + name, add_special_tokens=False)["input_ids"]
        seqs.append(prefix + cont)
        spans.append((len(prefix), len(prefix) + len(cont)))
    width = max(len(s) for s in seqs)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids = torch.tensor([s + [pad] * (width - len(s)) for s in seqs], device=model.device)
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs], device=model.device)
    logprobs = torch.log_softmax(model(input_ids=ids, attention_mask=mask).logits.float(), dim=-1)
    out = []
    for b, (start, end) in enumerate(spans):
        targets = ids[b, start:end]
        token_lp = logprobs[b, start - 1:end - 1].gather(1, targets[:, None]).squeeze(1)
        out.append(float(token_lp.mean()))
    return out


def log_softmax(values: list[float]) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    return v - (v.max() + math.log(np.exp(v - v.max()).sum()))


def evaluate(rows: list[dict]) -> dict:
    result = {}
    for w in WEIGHTS:
        correct = []
        for r in rows:
            ranker = log_softmax([c["ranker_score"] for c in r["candidates"]])
            llm = np.asarray(r["llm_scores"])
            combined = llm if w == "llm_only" else ranker + float(w) * llm
            correct.append(r["candidates"][int(np.argmax(combined))]["vessel_id"] == r["target"])
        result[str(w)] = float(np.mean(correct))
    result["ceiling_top5"] = float(np.mean([r["target"] in {c["vessel_id"] for c in r["candidates"]} for r in rows]))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--data", default="v7/colab_data")
    parser.add_argument("--out", default="v7/results")
    parser.add_argument("--limit", type=int, default=0, help="score only the first N rows (quick check)")
    parser.add_argument("--load-4bit", action="store_true")
    args = parser.parse_args()

    tokenizer, model = load(args.model, args.load_4bit)
    shot_names = {en for _, en in FEW_SHOT}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"model": args.model, "load_4bit": args.load_4bit}
    for setting in ("rules_v2", "rules_v4"):
        rows = [json.loads(line) for line in open(Path(args.data) / f"candidates_{setting}.jsonl", encoding="utf-8")]
        rows = [r for r in rows if r["target_name"] not in shot_names]
        if args.limit:
            rows = rows[:args.limit]
        start = time.time()
        for r in rows:
            r["llm_scores"] = score_row(tokenizer, model, r["query"], [c["name"] for c in r["candidates"]])
        seconds = time.time() - start
        summary[setting] = {"rows": len(rows), "seconds": round(seconds, 1),
                            "ms_per_row": round(1000 * seconds / max(len(rows), 1), 1), **evaluate(rows)}
        print(f"\n[{setting}] {len(rows)} rows, {seconds:.0f}s ({summary[setting]['ms_per_row']} ms/row)")
        print(f"  ranker only (w=0) : {summary[setting]['0.0']:.4f}")
        for w in WEIGHTS[1:]:
            print(f"  w={str(w):9s}       : {summary[setting][str(w)]:.4f}")
        print(f"  ceiling (top-5)   : {summary[setting]['ceiling_top5']:.4f}")
        tag = args.model.split("/")[-1] + ("-4bit" if args.load_4bit else "")
        with open(out_dir / f"scores_{setting}_{tag}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tag = args.model.split("/")[-1] + ("-4bit" if args.load_4bit else "")
    with open(out_dir / f"summary_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()
