"""Train the v5 Hangul LightGBM ranker (same as v4).

Usage:
    python v5/train.py --data dacon/data --out v5/submit/model

1. 5-fold cross-validation over the Hangul rows of train.csv, grouped by
   target vessel (held-out vessels are never seen in training, which matches
   the leaderboard). Lookup tables are rebuilt from the training folds only.
2. Final model trained on all Hangul rows; saves
   hangul_ranker.txt (LightGBM booster) and hangul_tables.json.
3. v5: saves train_memory.json (call sign / name+tonnage -> vessel, from train).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent / "submit" / "model"))
from baseline_lib import is_hangul_name  # noqa: E402
from hangul_ranker import FEATURE_NAMES, HangulFeaturizer, build_tables, save_tables  # noqa: E402
from train_memory import build_memory, save_memory  # noqa: E402

SEED = 42
PARAMS = dict(
    objective="lambdarank", n_estimators=400, learning_rate=0.03, num_leaves=7,   # v4: 15 -> 7
    min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
    reg_lambda=1.0, random_state=SEED, n_jobs=4, deterministic=True, force_row_wise=True,
    verbose=-1,
)


def build_dataset(rows: pd.DataFrame, featurizer: HangulFeaturizer):
    """Features for every (query, candidate) pair; label 1 for the true vessel."""
    xs, ys, groups, pools, found = [], [], [], [], []
    for row in rows.to_dict("records"):
        pool, ctx = featurizer.candidates(row)
        ids = [featurizer.ids[i] for i in pool]
        xs.append(featurizer.features(row, ctx))
        ys.append(np.array([float(i == row["target_vessel_id"]) for i in ids]))
        groups.append(len(pool))
        pools.append(ids)
        found.append(row["target_vessel_id"] in ids)
    return xs, ys, groups, pools, np.array(found)


def fit(xs, ys, groups, found) -> lgb.LGBMRanker:
    keep = [i for i in range(len(xs)) if found[i]]   # queries whose answer was retrieved
    model = lgb.LGBMRanker(**PARAMS)
    model.fit(np.vstack([xs[i] for i in keep]), np.concatenate([ys[i] for i in keep]),
              group=[groups[i] for i in keep], feature_name=list(FEATURE_NAMES))
    return model


def accuracy(model, xs, pools, targets) -> float:
    return float(np.mean([pool[int(np.argmax(model.predict(x)))] == t for x, pool, t in zip(xs, pools, targets)]))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dacon/data")
    parser.add_argument("--out", default="v5/submit/model")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    train = pd.read_csv(Path(args.data) / "train.csv", encoding="utf-8-sig")
    catalog = pd.read_csv(Path(args.data) / "vessel_catalog.csv", encoding="utf-8-sig")
    hangul = train[train["vessel_name"].map(is_hangul_name)].reset_index(drop=True)
    featurizer = HangulFeaturizer(catalog, build_tables(train, catalog))
    print(f"Hangul rows: {len(hangul)}, vessels: {hangul['target_vessel_id'].nunique()}")

    # ---- cross-validation
    start = time.time()
    oof_model, oof_heur, oof_found = [], [], []
    importance = np.zeros(len(FEATURE_NAMES))
    for fold, (fit_idx, val_idx) in enumerate(GroupKFold(args.folds).split(hangul, groups=hangul["target_vessel_id"])):
        held = set(hangul.loc[val_idx, "target_vessel_id"])
        featurizer.tables = build_tables(train[~train["target_vessel_id"].isin(held)], catalog)
        fit_rows, val_rows = hangul.loc[fit_idx], hangul.loc[val_idx]
        model = fit(*[d for i, d in enumerate(build_dataset(fit_rows, featurizer)) if i != 3])
        xs, _, _, pools, found = build_dataset(val_rows, featurizer)
        targets = val_rows["target_vessel_id"].tolist()
        oof_model += [p[int(np.argmax(model.predict(x)))] == t for x, p, t in zip(xs, pools, targets)]
        oof_heur += [p[0] == t for p, t in zip(pools, targets)]           # pools are sorted by heuristic
        oof_found += list(found)
        importance += model.booster_.feature_importance("gain")
        print(f"fold {fold}: ranker {np.mean(oof_model[-len(targets):]):.4f} "
              f"heuristic {np.mean(oof_heur[-len(targets):]):.4f}")
    print(f"\nCV ({time.time() - start:.0f}s)  candidate recall {np.mean(oof_found):.4f}")
    print(f"  heuristic top-1 : {np.mean(oof_heur):.4f}")
    print(f"  LightGBM ranker : {np.mean(oof_model):.4f}")
    print("  top features by gain:", ", ".join(
        f"{FEATURE_NAMES[i]}" for i in np.argsort(-importance)[:10]))

    # ---- final model on all Hangul rows
    tables = build_tables(train, catalog)
    featurizer.tables = tables
    xs, ys, groups, _, found = build_dataset(hangul, featurizer)
    model = fit(xs, ys, groups, found)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(out / "hangul_ranker.txt"))
    save_tables(tables, out / "hangul_tables.json")
    memory = build_memory(train)                         # v5: exact-match memory of train vessels
    save_memory(memory, out / "train_memory.json")
    print(f"\nSaved {out / 'hangul_ranker.txt'}, {out / 'hangul_tables.json'} and "
          f"{out / 'train_memory.json'} ({len(memory['call_sign'])} call signs, "
          f"{len(memory['name_tonnage'])} name+tonnage keys)")


if __name__ == "__main__":
    main()
