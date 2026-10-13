"""Local validation of the RandomForest baseline.

Two holdout schemes:
  random : 20% of rows (vessels may also appear in the training part)
  group  : 20% of target vessels held out entirely (unseen vessels)
Reports weighted accuracy and candidate recall split by Hangul / non-Hangul names.
"""

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dacon" / "data"
sys.path.insert(0, str(ROOT / "dacon" / "baseline_submit" / "model"))
from baseline_lib import (  # noqa: E402
    CatalogIndex,
    is_hangul_name,
    local_weighted_accuracy,
    make_training_pairs,
    predict_ids,
)

SEED = 42


def split(train: pd.DataFrame, scheme: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    if scheme == "random":
        mask = rng.random(len(train)) < 0.2
    else:
        vessels = train["target_vessel_id"].unique()
        held = set(rng.choice(vessels, size=int(len(vessels) * 0.2), replace=False))
        mask = train["target_vessel_id"].isin(held).to_numpy()
    return train[~mask].reset_index(drop=True), train[mask].reset_index(drop=True)


def candidate_recall(valid: pd.DataFrame, index: CatalogIndex) -> dict[str, float]:
    hit = np.array(
        [index.id_to_index[r["target_vessel_id"]] in index.candidates(r) for r in valid.to_dict("records")]
    )
    lang = valid["vessel_name"].map(is_hangul_name).to_numpy(dtype=bool)
    return {"recall_hangul": hit[lang].mean(), "recall_non_hangul": hit[~lang].mean()}


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", encoding="utf-8-sig")
    catalog = pd.read_csv(DATA / "vessel_catalog.csv", encoding="utf-8-sig")
    index = CatalogIndex(catalog)

    for scheme in ("random", "group"):
        fit, valid = split(train, scheme)
        start = time.time()
        x, y, _ = make_training_pairs(fit, index)
        model = RandomForestClassifier(
            n_estimators=60, max_depth=12, min_samples_leaf=10,
            class_weight="balanced_subsample", n_jobs=4, random_state=SEED,
        ).fit(x, y)
        predictions = predict_ids(model, valid, index)
        metrics = local_weighted_accuracy(valid, predictions)
        metrics.update(candidate_recall(valid, index))
        hangul = int(valid["vessel_name"].map(is_hangul_name).sum())
        print(f"[{scheme}] valid={len(valid)} (hangul={hangul}) {time.time() - start:.0f}s")
        for key, value in metrics.items():
            print(f"  {key:22s} {value:.4f}")


if __name__ == "__main__":
    main()
