"""Train the v9 non-Hangul LightGBM ranker (v6 + renamed-vessel token features).

Usage:
    python v9/train_latin.py --data dacon/data --out v9/submit/model

1. 5-fold CV over the non-Hangul rows of train.csv, grouped by target vessel,
   with flag / vessel-type tables rebuilt from the training folds only.
   The organizer's RandomForest is scored on the same folds for comparison.
2. Final model on all non-Hangul rows; saves latin_ranker.txt.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent / "submit" / "model"))
from baseline_lib import is_hangul_name, make_training_pairs  # noqa: E402
from hangul_ranker import build_tables  # noqa: E402
from latin_ranker import FEATURE_NAMES, LatinFeaturizer  # noqa: E402

SEED = 42
PARAMS = dict(
    objective="lambdarank", n_estimators=400, learning_rate=0.03, num_leaves=15,
    min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    reg_lambda=1.0, random_state=SEED, n_jobs=4, deterministic=True, force_row_wise=True,
    verbose=-1,
)


_CANDIDATES: dict = {}   # sample_id -> (pool, ctx); candidates do not depend on the lookup tables


def build_dataset(rows: pd.DataFrame, featurizer: LatinFeaturizer):
    xs, ys, groups, pools, found = [], [], [], [], []
    for row in rows.to_dict("records"):
        if row["sample_id"] not in _CANDIDATES:
            _CANDIDATES[row["sample_id"]] = featurizer.candidates(row)
        pool, ctx = _CANDIDATES[row["sample_id"]]
        ids = [featurizer.ids[i] for i in pool]
        xs.append(featurizer.features(row, ctx))
        ys.append(np.array([float(i == row["target_vessel_id"]) for i in ids]))
        groups.append(len(pool))
        pools.append(ids)
        found.append(row["target_vessel_id"] in ids)
    return xs, ys, groups, pools, np.array(found)


def fit(xs, ys, groups, found) -> lgb.LGBMRanker:
    keep = [i for i in range(len(xs)) if found[i]]
    model = lgb.LGBMRanker(**PARAMS)
    model.fit(np.vstack([xs[i] for i in keep]), np.concatenate([ys[i] for i in keep]),
              group=[groups[i] for i in keep], feature_name=list(FEATURE_NAMES))
    return model


def rf_accuracy(fit_rows: pd.DataFrame, val_rows: pd.DataFrame, featurizer: LatinFeaturizer) -> list[bool]:
    index = featurizer.index
    x, y, _ = make_training_pairs(fit_rows, index)
    rf = RandomForestClassifier(n_estimators=60, max_depth=12, min_samples_leaf=10,
                                class_weight="balanced_subsample", n_jobs=4, random_state=SEED).fit(x, y)
    out = []
    for row in val_rows.to_dict("records"):
        cand = index.candidates(row)
        scores = rf.predict_proba(np.asarray([index.pair_features(row, i) for i in cand], dtype=np.float32))[:, 1]
        out.append(index.ids[cand[int(np.argmax(scores))]] == row["target_vessel_id"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dacon/data")
    parser.add_argument("--out", default="v9/submit/model")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    train = pd.read_csv(Path(args.data) / "train.csv", encoding="utf-8-sig")
    catalog = pd.read_csv(Path(args.data) / "vessel_catalog.csv", encoding="utf-8-sig")
    latin = train[~train["vessel_name"].map(is_hangul_name)].reset_index(drop=True)
    featurizer = LatinFeaturizer(catalog, build_tables(train, catalog), workers=-1)
    print(f"Non-Hangul rows: {len(latin)}, vessels: {latin['target_vessel_id'].nunique()}")

    start = time.time()
    oof_lgb, oof_rf, oof_found = [], [], []
    for fold, (fit_idx, val_idx) in enumerate(GroupKFold(args.folds).split(latin, groups=latin["target_vessel_id"])):
        held = set(latin.loc[val_idx, "target_vessel_id"])
        featurizer.tables = build_tables(train[~train["target_vessel_id"].isin(held)], catalog)
        fit_rows, val_rows = latin.loc[fit_idx], latin.loc[val_idx]
        xs, ys, groups, _, found = build_dataset(fit_rows, featurizer)
        model = fit(xs, ys, groups, found)
        vxs, _, _, vpools, vfound = build_dataset(val_rows, featurizer)
        targets = val_rows["target_vessel_id"].tolist()
        oof_lgb += [p[int(np.argmax(model.predict(x)))] == t for x, p, t in zip(vxs, vpools, targets)]
        oof_found += list(vfound)
        oof_rf += rf_accuracy(fit_rows, val_rows, featurizer)
        print(f"fold {fold}: ranker {np.mean(oof_lgb[-len(targets):]):.4f} "
              f"RF baseline {np.mean(oof_rf[-len(targets):]):.4f} ({time.time() - start:.0f}s)")
    print(f"\nCV candidate recall {np.mean(oof_found):.4f}")
    print(f"  RF baseline     : {np.mean(oof_rf):.4f}")
    print(f"  LightGBM ranker : {np.mean(oof_lgb):.4f}")

    featurizer.tables = build_tables(train, catalog)
    xs, ys, groups, _, found = build_dataset(latin, featurizer)
    model = fit(xs, ys, groups, found)
    out = Path(args.out)
    model.booster_.save_model(str(out / "latin_ranker.txt"))
    importance = model.booster_.feature_importance("gain")
    print("top features by gain:", ", ".join(FEATURE_NAMES[i] for i in np.argsort(-importance)[:10]))
    print(f"Saved {out / 'latin_ranker.txt'}")


if __name__ == "__main__":
    main()
