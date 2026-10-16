"""DACON inference entry point (v11: v10 + tonnage cap on Hangul candidates; v10: v9 + training on tonnage-free copies, wider retrieval without tonnage).

v9 over v8: reverse-direction transliteration features, numbers kept out of
transliteration, digit-match bug fixed, renamed-vessel handling for non-Hangul names.

Hangul vessel names: candidate generation + LightGBM ranker (hangul_ranker.py), with a
transliteration model learned from train.csv (translit.py, new in v8) for retrieval and features.
Other names: full-catalog typo-tolerant search + LightGBM ranker (latin_ranker.py, new in v6).
Every row is predicted from its own values, the official catalog and lookup
tables learned from train.csv only.
"""

from pathlib import Path
import sys

import lightgbm as lgb
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent / "model"
sys.path.insert(0, str(MODEL_DIR))
from baseline_lib import is_hangul_name
from hangul_ranker import FEATURE_NAMES as HANGUL_FEATURES, HangulRanker, load_tables
from latin_ranker import FEATURE_NAMES as LATIN_FEATURES, LatinRanker
from translit import ReverseTransliterator, Transliterator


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
    test = pd.read_csv(test_path, encoding="utf-8-sig")
    catalog = pd.read_csv(catalog_path, encoding="utf-8-sig")
    if test["sample_id"].isna().any() or not test["sample_id"].is_unique:
        raise ValueError("test.csv sample_id must be non-null and unique")

    tables = load_tables(MODEL_DIR / "hangul_tables.json")
    hangul = HangulRanker(catalog, tables, load_booster("hangul_ranker.txt", HANGUL_FEATURES),
                          Transliterator.load(MODEL_DIR / "translit.json"),
                          ReverseTransliterator.load(MODEL_DIR / "translit_reverse.json"))
    latin = LatinRanker(catalog, tables, load_booster("latin_ranker.txt", LATIN_FEATURES))
    predictions = [
        hangul.predict(row) if is_hangul_name(row.get("vessel_name")) else latin.predict(row)
        for row in test.to_dict("records")
    ]
    if len(predictions) != len(test) or not set(predictions).issubset(set(catalog["vessel_id"].astype(str))):
        raise ValueError("Invalid catalog predictions")
    result = pd.DataFrame({"sample_id": test["sample_id"], "target_vessel_id": predictions})
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8")
    print(f"Saved {len(result)} predictions to {output_path}")
    return output_path


if __name__ == "__main__":
    run()
