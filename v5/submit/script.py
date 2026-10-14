"""DACON inference entry point (v5).

1. Vessels seen in train.csv: exact lookup by call sign, then by exact name and
   tonnage (train_memory.py).
2. Otherwise, Hangul vessel names: candidate generation + LightGBM ranker
   (hangul_ranker.py); other names: the RandomForest baseline ranker.
Every row is predicted from its own values, the official catalog and lookup
tables learned from train.csv only.
"""

from pathlib import Path
import sys

import joblib
import lightgbm as lgb
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent / "model"
sys.path.insert(0, str(MODEL_DIR))
from baseline_lib import CatalogIndex, FEATURE_NAMES, is_hangul_name, predict_ids
from hangul_ranker import FEATURE_NAMES as HANGUL_FEATURES, HangulRanker, load_tables
from train_memory import load_memory, lookup


def run(
    test_path: str | Path = "data/test.csv",
    catalog_path: str | Path = "data/vessel_catalog.csv",
    output_path: str | Path = "output/submission.csv",
) -> Path:
    test = pd.read_csv(test_path, encoding="utf-8-sig")
    catalog = pd.read_csv(catalog_path, encoding="utf-8-sig")
    bundle = joblib.load(MODEL_DIR / "rf.pkl")
    if tuple(bundle["feature_names"]) != FEATURE_NAMES:
        raise ValueError("Model and feature code versions do not match")
    booster = lgb.Booster(model_file=str(MODEL_DIR / "hangul_ranker.txt"))
    if tuple(booster.feature_name()) != HANGUL_FEATURES:
        raise ValueError("Hangul ranker and feature code versions do not match")
    if test["sample_id"].isna().any() or not test["sample_id"].is_unique:
        raise ValueError("test.csv sample_id must be non-null and unique")

    index = CatalogIndex(catalog)
    hangul = HangulRanker(catalog, load_tables(MODEL_DIR / "hangul_tables.json"), booster)
    memory = load_memory(MODEL_DIR / "train_memory.json")
    predictions = predict_ids(bundle["model"], test, index)
    for position, row in enumerate(test.to_dict("records")):
        remembered = lookup(memory, row)
        if remembered is not None and remembered in index.id_to_index:
            predictions[position] = remembered
        elif is_hangul_name(row.get("vessel_name")):
            predictions[position] = hangul.predict(row)
    if len(predictions) != len(test) or not set(predictions).issubset(index.id_to_index):
        raise ValueError("Invalid catalog predictions")
    result = pd.DataFrame(
        {"sample_id": test["sample_id"], "target_vessel_id": predictions}
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Saved {len(result)} predictions to {output_path}")
    return output_path


if __name__ == "__main__":
    run()
