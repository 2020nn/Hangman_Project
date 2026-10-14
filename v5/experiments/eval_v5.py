"""Validate v5 (train memory + v4 models) on the same holdouts, and check row independence.

The memory, the Hangul ranker, its tables and the RandomForest are rebuilt from
the training part of each split only.
  random : held-out rows whose vessel also appears in training -> memory applies
  group  : held-out vessels never appear in training -> memory cannot help,
           so v5 must equal v4 here
"""

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dacon" / "data"
sys.path.insert(0, str(ROOT / "v5" / "submit" / "model"))
sys.path.insert(0, str(ROOT / "v5"))
sys.path.insert(0, str(ROOT / "v2" / "experiments"))
from baseline_lib import (  # noqa: E402
    CatalogIndex, is_hangul_name, local_weighted_accuracy, make_training_pairs, predict_ids,
)
from eval_baseline import SEED, split  # noqa: E402
from hangul_ranker import HangulFeaturizer, HangulRanker, build_tables  # noqa: E402
from train import build_dataset, fit  # noqa: E402
from train_memory import build_memory, lookup  # noqa: E402


def predict(rf, ranker, memory, rows: pd.DataFrame, index: CatalogIndex) -> tuple[list[str], int]:
    predictions = predict_ids(rf, rows, index)
    hits = 0
    for position, row in enumerate(rows.to_dict("records")):
        remembered = lookup(memory, row)
        if remembered is not None and remembered in index.id_to_index:
            predictions[position] = remembered
            hits += 1
        elif is_hangul_name(row.get("vessel_name")):
            predictions[position] = ranker.predict(row)
    return predictions, hits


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
        memory = build_memory(fit_rows)

        start = time.time()
        predictions, hits = predict(rf, ranker, memory, valid, index)
        seen = valid["target_vessel_id"].isin(set(fit_rows["target_vessel_id"])).mean()
        print(f"[{scheme}] valid={len(valid)} vessels seen in training {seen:.1%}, "
              f"memory hits {hits} ({hits / len(valid):.1%}), predict {time.time() - start:.1f}s")
        for key, value in local_weighted_accuracy(valid, predictions).items():
            print(f"  {key:22s} {value:.4f}")

        reference = dict(zip(valid["sample_id"], predictions))
        shuffled = valid.sample(frac=1, random_state=7).reset_index(drop=True)
        same = all(reference[s] == p for s, p in zip(shuffled["sample_id"], predict(rf, ranker, memory, shuffled, index)[0]))
        singles = valid.sample(50, random_state=3)
        same &= all(reference[r["sample_id"]] == predict(rf, ranker, memory, singles.iloc[[i]], index)[0][0]
                    for i, r in enumerate(singles.to_dict("records")))
        print(f"  row_independent        {same}")


if __name__ == "__main__":
    main()
