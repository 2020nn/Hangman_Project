"""Validate v2 (Hangul phonetic matcher + RF baseline) and check row independence."""

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dacon" / "data"
sys.path.insert(0, str(ROOT / "v2" / "submit" / "model"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_lib import (  # noqa: E402
    CatalogIndex, is_hangul_name, local_weighted_accuracy, make_training_pairs, predict_ids,
)
from eval_baseline import SEED, split  # noqa: E402
from hangul_matcher import HangulMatcher  # noqa: E402


def predict(model, rows: pd.DataFrame, index: CatalogIndex, matcher: HangulMatcher) -> list[str]:
    predictions = predict_ids(model, rows, index)
    for position, row in enumerate(rows.to_dict("records")):
        if is_hangul_name(row.get("vessel_name")):
            predictions[position] = matcher.predict(row)
    return predictions


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", encoding="utf-8-sig")
    catalog = pd.read_csv(DATA / "vessel_catalog.csv", encoding="utf-8-sig")
    index = CatalogIndex(catalog)
    matcher = HangulMatcher(catalog)

    for scheme in ("random", "group"):
        fit, valid = split(train, scheme)
        x, y, _ = make_training_pairs(fit, index)
        model = RandomForestClassifier(
            n_estimators=60, max_depth=12, min_samples_leaf=10,
            class_weight="balanced_subsample", n_jobs=4, random_state=SEED,
        ).fit(x, y)
        start = time.time()
        predictions = predict(model, valid, index, matcher)
        elapsed = time.time() - start
        print(f"[{scheme}] valid={len(valid)} predict {elapsed:.1f}s")
        for key, value in local_weighted_accuracy(valid, predictions).items():
            print(f"  {key:22s} {value:.4f}")

        # Row independence: shuffled order and single-row runs must give identical predictions.
        reference = dict(zip(valid["sample_id"], predictions))
        shuffled = valid.sample(frac=1, random_state=7).reset_index(drop=True)
        same = all(reference[s] == p for s, p in zip(shuffled["sample_id"], predict(model, shuffled, index, matcher)))
        singles = valid.sample(50, random_state=3)
        same &= all(reference[r["sample_id"]] == predict(model, singles.iloc[[i]], index, matcher)[0]
                    for i, r in enumerate(singles.to_dict("records")))
        print(f"  row_independent        {same}")


if __name__ == "__main__":
    main()
