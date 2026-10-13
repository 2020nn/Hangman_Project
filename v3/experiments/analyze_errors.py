"""Error analysis for v3 (Hangul LightGBM ranker), using out-of-fold predictions.

Every Hangul row is predicted by a ranker that never saw its vessel
(vessel-grouped 5-fold CV, tables rebuilt per fold), so the errors reflect
what happens on unseen test vessels. Writes v3_hangul_errors.csv next to this file.
"""

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dacon" / "data"
sys.path.insert(0, str(ROOT / "v3" / "submit" / "model"))
sys.path.insert(0, str(ROOT / "v3"))
from baseline_lib import is_hangul_name  # noqa: E402
from hangul_ranker import FEATURE_NAMES, HangulFeaturizer, build_tables  # noqa: E402
from train import build_dataset, fit  # noqa: E402

F = {name: i for i, name in enumerate(FEATURE_NAMES)}


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", encoding="utf-8-sig")
    catalog = pd.read_csv(DATA / "vessel_catalog.csv", encoding="utf-8-sig")
    cat = catalog.set_index("vessel_id")
    hangul = train[train["vessel_name"].map(is_hangul_name)].reset_index(drop=True)
    featurizer = HangulFeaturizer(catalog, build_tables(train, catalog))

    records = []
    for fit_idx, val_idx in GroupKFold(5).split(hangul, groups=hangul["target_vessel_id"]):
        held = set(hangul.loc[val_idx, "target_vessel_id"])
        featurizer.tables = build_tables(train[~train["target_vessel_id"].isin(held)], catalog)
        xs, ys, groups, _, found = build_dataset(hangul.loc[fit_idx], featurizer)
        model = fit(xs, ys, groups, found)
        val = hangul.loc[val_idx]
        vxs, _, _, vpools, vfound = build_dataset(val, featurizer)
        for row, x, pool, ok in zip(val.to_dict("records"), vxs, vpools, vfound):
            scores = model.predict(x)
            order = np.argsort(-scores, kind="stable")
            win = order[0]
            rec = {**row, "pred_id": pool[win], "retrieved": ok,
                   "rank": int(np.flatnonzero(np.array(pool)[order] == row["target_vessel_id"])[0]) if ok else -1,
                   "win_score": scores[win]}
            for name in ("cons_sim_best", "roman_lev", "roman_jw", "gap_min", "flag_prob", "type_prob", "heuristic_rank"):
                rec[f"win_{name}"] = x[win, F[name]]
                if ok:
                    t = pool.index(row["target_vessel_id"])
                    rec[f"true_{name}"] = x[t, F[name]]
                    rec["true_score"] = scores[t]
            records.append(rec)

    df = pd.DataFrame(records)
    for side, col in (("true", "target_vessel_id"), ("pred", "pred_id")):
        df[f"{side}_name"] = df[col].map(cat["vessel_name"])
        df[f"{side}_flag"] = df[col].map(cat["flag_name"])
        df[f"{side}_type"] = df[col].map(cat["vessel_type"])
        df[f"{side}_gt"] = df[col].map(cat["gross_tonnage"])
    df["correct"] = df["pred_id"] == df["target_vessel_id"]
    wrong = df[~df["correct"]].copy()

    print(f"=== v3 out-of-fold Hangul: {len(df)} rows, accuracy {df['correct'].mean():.4f}, "
          f"errors {len(wrong)} ({wrong['target_vessel_id'].nunique()} vessels)")
    print("answer rank among errors:", dict(Counter(
        pd.cut(wrong["rank"], [-2, -1, 1, 2, 5, 40], labels=["not retrieved", "2nd", "3rd", "4-5th", "6th+"]))))

    lost = wrong[wrong["retrieved"]]
    name_worse = lost["true_cons_sim_best"] < lost["win_cons_sim_best"]
    roman_worse = lost["true_roman_lev"] < lost["win_roman_lev"]
    print(f"retrieved but ranked lower: {len(lost)}")
    print(f"  answer's consonant-key similarity lower than winner's: {name_worse.sum()}")
    print(f"  answer's romanized similarity lower than winner's:     {roman_worse.sum()}")
    print(f"  both name similarities lower (name signal points to the wrong vessel): {(name_worse & roman_worse).sum()}")
    print(f"  answer has higher or equal name similarity on both (lost on other signals): {(~name_worse & ~roman_worse).sum()}")
    print(f"  answer's flag agreement lower than winner's: {(lost['true_flag_prob'] < lost['win_flag_prob']).sum()}")
    print(f"  answer's type agreement lower than winner's: {(lost['true_type_prob'] < lost['win_type_prob']).sum()}")
    print(f"  answer's tonnage gap larger than winner's:   {(lost['true_gap_min'] > lost['win_gap_min']).sum()}")

    print("\n--- all errors, one line per vessel (query | answer | predicted | answer/winner: cons sim, roman sim, gap, flag p, type p) ---")
    for r in wrong.drop_duplicates("target_vessel_id").sort_values("rank").itertuples():
        def side(prefix):
            vals = [getattr(r, f"{prefix}_{k}", np.nan) for k in ("cons_sim_best", "roman_lev", "gap_min", "flag_prob", "type_prob")]
            return "/".join("-" if pd.isna(v) else f"{v:.2f}" for v in vals)
        n = int((wrong["target_vessel_id"] == r.target_vessel_id).sum())
        print(f"[rank {r.rank:>2}] x{n} {r.vessel_name} | {r.true_name} ({r.true_flag}, {r.true_type}) | "
              f"{r.pred_name} ({r.pred_flag}, {r.pred_type}) | true {side('true')} | win {side('win')} | "
              f"query flag {r.flag_name}, type {r.vessel_type}")

    out = wrong.drop(columns=["call_sign"])
    out.to_csv(Path(__file__).with_name("v3_hangul_errors.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
