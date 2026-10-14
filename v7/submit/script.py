"""DACON inference entry point (v7).

Hangul vessel names: v6 LightGBM ranker; when it is unsure, its top-5 candidates
are re-scored with a pretrained LLM (llm_reranker.py, new in v7).
Other names: full-catalog typo-tolerant search + LightGBM ranker (as in v6).
Every row is predicted from its own values, the official catalog, lookup tables
learned from train.csv, and the model files in model/.
"""

from pathlib import Path
import sys
import time

import lightgbm as lgb
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent / "model"
sys.path.insert(0, str(MODEL_DIR))
from baseline_lib import is_hangul_name
from hangul_ranker import FEATURE_NAMES as HANGUL_FEATURES, HangulRanker, load_tables
from latin_ranker import FEATURE_NAMES as LATIN_FEATURES, LatinRanker
from llm_reranker import LLMReranker


def load_booster(name: str, features: tuple) -> lgb.Booster:
    booster = lgb.Booster(model_file=str(MODEL_DIR / name))
    if tuple(booster.feature_name()) != features:
        raise ValueError(f"{name} and feature code versions do not match")
    return booster


def run(
    test_path: str | Path = "data/test.csv",
    catalog_path: str | Path = "data/vessel_catalog.csv",
    output_path: str | Path = "output/submission.csv",
) -> Path:
    start = time.time()
    test = pd.read_csv(test_path, encoding="utf-8-sig")
    catalog = pd.read_csv(catalog_path, encoding="utf-8-sig")
    if test["sample_id"].isna().any() or not test["sample_id"].is_unique:
        raise ValueError("test.csv sample_id must be non-null and unique")

    tables = load_tables(MODEL_DIR / "hangul_tables.json")
    hangul = HangulRanker(catalog, tables, load_booster("hangul_ranker.txt", HANGUL_FEATURES))
    latin = LatinRanker(catalog, tables, load_booster("latin_ranker.txt", LATIN_FEATURES))
    llm = LLMReranker(MODEL_DIR / "llm")
    names = dict(zip(catalog["vessel_id"].astype(str), catalog["vessel_name"].astype(str)))

    predictions = []
    for row in test.to_dict("records"):
        if is_hangul_name(row.get("vessel_name")):
            ids, scores = hangul.rank(row, top_k=5)
            predictions.append(llm.choose(str(row["vessel_name"]), ids, [names[i] for i in ids], scores))
        else:
            predictions.append(latin.predict(row))
    if len(predictions) != len(test) or not set(predictions).issubset(names):
        raise ValueError("Invalid catalog predictions")
    result = pd.DataFrame({"sample_id": test["sample_id"], "target_vessel_id": predictions})
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Saved {len(result)} predictions to {output_path} "
          f"({llm.calls} LLM calls, {time.time() - start:.0f}s)")
    return output_path


if __name__ == "__main__":
    run()
