"""Save Qwen2.5-7B-Instruct as 4-bit weights into the v7 submission (run on a Colab GPU).

The evaluation server has no internet and a 10 GB zip limit, so the LLM ships
inside model/llm/ already quantized (~5.5 GB instead of ~15 GB). Also pins the
bitsandbytes version used here in requirements.txt so the server installs the
same one.

Usage:
    python v7/build_llm.py --out v7/submit/model/llm
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import bitsandbytes
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = "Qwen/Qwen2.5-7B-Instruct"   # Apache-2.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="v7/submit/model/llm")
    args = parser.parse_args()
    assert torch.cuda.is_available(), "a GPU is needed to quantize"
    out = Path(args.out)
    shutil.rmtree(out, ignore_errors=True)

    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=quant, device_map={"": 0})
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(MODEL).save_pretrained(out)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9
    print(f"Saved {MODEL} (4-bit) to {out}: {size:.2f} GB")

    requirements = out.parents[1] / "requirements.txt"
    requirements.write_text(
        "# Preinstalled on the evaluation image: torch, transformers, accelerate, lightgbm, rapidfuzz, Unidecode, pandas, numpy.\n"
        "# bitsandbytes loads the 4-bit LLM weights in model/llm/ (same version used to save them).\n"
        f"bitsandbytes=={bitsandbytes.__version__}\n", encoding="utf-8")
    print(f"Pinned bitsandbytes=={bitsandbytes.__version__} in {requirements}")


if __name__ == "__main__":
    main()
