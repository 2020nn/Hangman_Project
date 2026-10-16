"""Does the learned transliteration help on unseen name patterns?

Vessel-grouped 5-fold CV over the Hangul rows. In each fold the transliterator,
the lookup tables and the ranker are trained on the training vessels only.

Settings:
  rules_v2 : phonetic rules from before any error analysis (test-like: v6 scores
             ~96.8% here and this setting predicted the v7 leaderboard gain)
  rules_v4 : the submitted rules
Variants:
  v6 : no transliteration (the translit features are constant zeros)
  v8 : + candidates retrieved by learned spellings + transliteration features
Reports candidate recall, answer-in-top-5 (what the v7 LLM can choose from) and top-1.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dacon" / "data"
sys.path.insert(0, str(ROOT / "v8" / "submit" / "model"))
sys.path.insert(0, str(ROOT / "v8"))
import hangul_ranker as hr  # noqa: E402
from baseline_lib import is_hangul_name  # noqa: E402
from train import build_dataset, fit  # noqa: E402
from translit import Transliterator  # noqa: E402


def use_v2_rules() -> None:
    spec = importlib.util.spec_from_file_location("phonetic_v2", ROOT / "v2" / "submit" / "model" / "phonetic.py")
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    hr.hangul_key = v2.hangul_key
    hr.english_key = lambda n, spell_initialisms=False, keep_r=False, alt=False: v2.english_key(n, spell_initialisms)


def fit_translit(rows: pd.DataFrame, names: pd.Series) -> Transliterator:
    vessels = rows.drop_duplicates("target_vessel_id")
    return Transliterator().fit([(k, names[v]) for k, v in zip(vessels["vessel_name"], vessels["target_vessel_id"])])


def build_dataset_oof(rows: pd.DataFrame, featurizer, names: pd.Series, inner: int = 5):
    """Ranker training data whose transliteration features come from a model that
    did not see the row's vessel (inner vessel-grouped folds), so the ranker learns
    how much to trust them on unseen names."""
    parts = [[], [], [], [], []]
    rows = rows.reset_index(drop=True)
    for keep_idx, part_idx in GroupKFold(inner).split(rows, groups=rows["target_vessel_id"]):
        featurizer.translit = fit_translit(rows.loc[keep_idx], names)
        for bucket, values in zip(parts, build_dataset(rows.loc[part_idx], featurizer)):
            bucket.extend(values)
    parts[4] = np.array(parts[4])
    return parts


def run(train: pd.DataFrame, catalog: pd.DataFrame, use_translit: bool) -> dict:
    names = catalog.set_index("vessel_id")["vessel_name"]
    hangul = train[train["vessel_name"].map(is_hangul_name)].reset_index(drop=True)
    featurizer = hr.HangulFeaturizer(catalog, hr.build_tables(train, catalog))
    recall, top5, top1 = [], [], []
    for fit_idx, val_idx in GroupKFold(5).split(hangul, groups=hangul["target_vessel_id"]):
        fit_rows = hangul.loc[fit_idx]
        held = set(hangul.loc[val_idx, "target_vessel_id"])
        featurizer.tables = hr.build_tables(train[~train["target_vessel_id"].isin(held)], catalog)
        if use_translit:
            data = build_dataset_oof(fit_rows, featurizer, names)
            featurizer.translit = fit_translit(fit_rows, names)      # full model for the held-out vessels
        else:
            featurizer.translit = None
            data = build_dataset(fit_rows, featurizer)
        model = fit(*[d for i, d in enumerate(data) if i != 3])
        xs, _, _, pools, found = build_dataset(hangul.loc[val_idx], featurizer)
        for x, pool, ok, target in zip(xs, pools, found, hangul.loc[val_idx, "target_vessel_id"]):
            order = np.argsort(-model.predict(x), kind="stable")
            recall.append(ok)
            top5.append(target in {pool[i] for i in order[:5]})
            top1.append(pool[order[0]] == target)
    return {"candidate_recall": np.mean(recall), "answer_in_top5": np.mean(top5), "top1": np.mean(top1)}


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", encoding="utf-8-sig")
    catalog = pd.read_csv(DATA / "vessel_catalog.csv", encoding="utf-8-sig")
    results = {}
    for setting in ("rules_v4", "rules_v2"):
        if setting == "rules_v2":
            use_v2_rules()
        for variant, flag in (("v8", True),):
            results[(setting, variant)] = run(train, catalog, flag)
            r = results[(setting, variant)]
            print(f"[{setting}] {variant}: candidate recall {r['candidate_recall']:.4f} | "
                  f"answer in top-5 {r['answer_in_top5']:.4f} | top-1 {r['top1']:.4f}", flush=True)


if __name__ == "__main__":
    main()
