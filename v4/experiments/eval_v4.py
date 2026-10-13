"""Validate v4 end to end on the same holdouts as v1-v3, and check row independence.

The Hangul ranker, its lookup tables and the RandomForest are all retrained on
the training part of each split, so held-out rows are never seen.
"""

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dacon" / "data"
sys.path.insert(0, str(ROOT / "v4" / "submit" / "model"))
sys.path.insert(0, str(ROOT / "v4"))
sys.path.insert(0, str(ROOT / "v2" / "experiments"))
from baseline_lib import (  # noqa: E402
    CatalogIndex, is_hangul_name, local_weighted_accuracy, make_training_pairs, predict_ids,
)
from eval_baseline import SEED, split  # noqa: E402
from hangul_ranker import HangulFeaturizer, HangulRanker, build_tables  # noqa: E402
from train import build_dataset, fit  # noqa: E402


def predict(rf, ranker: HangulRanker, rows: pd.DataFrame, index: CatalogIndex) -> list[str]:
    predictions = predict_ids(rf, rows, index)
    for position, row in enumerate(rows.to_dict("records")):
        if is_hangul_name(row.get("vessel_name")):
            predictions[position] = ranker.predict(row)
    return predictions


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", encoding="utf-8-sig")
    catalog = pd.read_csv(DATA / "vessel_catalog.csv", encoding="utf-8-sig")
    index = CatalogIndex(catalog)

    for scheme in ("random", "group"):
        fit_rows, valid = split(train, scheme)
        x, y, _ = make_training_pairs(fit_rows, index)
        rf = RandomForestClassifier(
            n_estimators=60, max_depth=12, min_samples_leaf=10,
            class_weight="balanced_subsample", n_jobs=4, random_state=SEED,
        ).fit(x, y)
        featurizer = HangulFeaturizer(catalog, build_tables(fit_rows, catalog))
        hangul_fit = fit_rows[fit_rows["vessel_name"].map(is_hangul_name)]
        xs, ys, groups, _, found = build_dataset(hangul_fit, featurizer)
        ranker = HangulRanker.__new__(HangulRanker)
        ranker.featurizer, ranker.booster = featurizer, fit(xs, ys, groups, found).booster_

        start = time.time()
        predictions = predict(rf, ranker, valid, index)
        print(f"[{scheme}] valid={len(valid)} predict {time.time() - start:.1f}s")
        for key, value in local_weighted_accuracy(valid, predictions).items():
            print(f"  {key:22s} {value:.4f}")

        reference = dict(zip(valid["sample_id"], predictions))
        shuffled = valid.sample(frac=1, random_state=7).reset_index(drop=True)
        same = all(reference[s] == p for s, p in zip(shuffled["sample_id"], predict(rf, ranker, shuffled, index)))
        singles = valid[valid["vessel_name"].map(is_hangul_name)].sample(50, random_state=3)
        same &= all(reference[r["sample_id"]] == predict(rf, ranker, singles.iloc[[i]], index)[0]
                    for i, r in enumerate(singles.to_dict("records")))
        print(f"  row_independent        {same}")


if __name__ == "__main__":
    main()
