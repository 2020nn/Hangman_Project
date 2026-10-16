"""Do monotone constraints (better gap / digits / similarity never lowers a score) help v9 Hangul?

(Earlier run of this script: averaging 5 seeds or mixed tree sizes changed nothing, same 6 errors.)

The fold datasets (with out-of-fold transliteration features) are built once
per setting; then each ranker variant is trained on the same data, so the
comparison isolates the model, not the features.
"""

from __future__ import annotations

from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dacon" / "data"
sys.path.insert(0, str(ROOT / "v9" / "submit" / "model"))
sys.path.insert(0, str(ROOT / "v9"))
sys.path.insert(0, str(ROOT / "v9" / "experiments"))
import hangul_ranker as hr  # noqa: E402
from baseline_lib import is_hangul_name  # noqa: E402
from eval_v9_cv import use_v2_rules  # noqa: E402
from train import PARAMS, build_dataset, build_dataset_oof, set_translit  # noqa: E402

INCREASING = {"cons_sim", "cons_sim_spelled", "cons_sim_keep_r", "cons_sim_alt", "cons_sim_best", "cons_exact",
              "roman_lev", "roman_jw", "roman_partial", "roman_token_sort", "roman_first_token_jw", "digits_match",
              "gap_exact", "flag_prob", "flag_is_top", "type_prob", "type_is_top", "translit_sim", "translit_logprob",
              "rev_logprob"}
DECREASING = {"gap_gt", "gap_igt", "gap_min", "gap_rank"}


def monotone(names_inc, names_dec):
    return [1 if f in names_inc else -1 if f in names_dec else 0 for f in hr.FEATURE_NAMES]


VARIANTS = {
    "single (v9)": [dict()],
    "monotone: gap + digits": [dict(monotone_constraints=monotone({"digits_match"}, DECREASING),
                                    monotone_constraints_method="advanced")],
    "monotone: all signals": [dict(monotone_constraints=monotone(INCREASING, DECREASING),
                                   monotone_constraints_method="advanced")],
}


def train_one(data, override):
    xs, ys, groups, _, found = data
    keep = [i for i in range(len(xs)) if found[i]]
    model = lgb.LGBMRanker(**{**PARAMS, **override})
    model.fit(np.vstack([xs[i] for i in keep]), np.concatenate([ys[i] for i in keep]), group=[groups[i] for i in keep])
    return model


def run(train, catalog, setting):
    names = catalog.set_index("vessel_id")["vessel_name"]
    hangul = train[train["vessel_name"].map(is_hangul_name)].reset_index(drop=True)
    featurizer = hr.HangulFeaturizer(catalog, hr.build_tables(train, catalog))
    folds = []
    for fit_idx, val_idx in GroupKFold(5).split(hangul, groups=hangul["target_vessel_id"]):
        held = set(hangul.loc[val_idx, "target_vessel_id"])
        featurizer.tables = hr.build_tables(train[~train["target_vessel_id"].isin(held)], catalog)
        data = build_dataset_oof(hangul.loc[fit_idx], featurizer, names)
        set_translit(featurizer, hangul.loc[fit_idx], names)
        vx, _, _, vp, _ = build_dataset(hangul.loc[val_idx], featurizer)
        folds.append((data, vx, vp, hangul.loc[val_idx, "target_vessel_id"].tolist()))
    for name, overrides in VARIANTS.items():
        correct = []
        for data, vx, vp, targets in folds:
            models = [train_one(data, o) for o in overrides]
            for x, pool, target in zip(vx, vp, targets):
                scores = np.mean([m.predict(x) for m in models], axis=0)
                correct.append(pool[int(np.argmax(scores))] == target)
        print(f"[{setting}] {name:22s} top-1 {np.mean(correct):.4f} (errors {len(correct) - sum(correct)})", flush=True)


def main():
    train = pd.read_csv(DATA / "train.csv", encoding="utf-8-sig")
    catalog = pd.read_csv(DATA / "vessel_catalog.csv", encoding="utf-8-sig")
    run(train, catalog, "rules_v4")
    use_v2_rules()
    run(train, catalog, "rules_v2")


if __name__ == "__main__":
    main()
