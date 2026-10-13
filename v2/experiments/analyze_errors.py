"""Error analysis for v2 (phonetic-key matcher).

Hangul rows: the matcher has no learned parameters, so all Hangul rows in train
are analysed. For each row we record where the answer ranks, why it lost, and
whether flag / vessel type could have separated it from the winner.
Non-Hangul rows: group-split holdout with the RandomForest baseline.
Also simulates missing tonnage on Hangul rows to test the fallback path.
"""

from collections import Counter
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dacon" / "data"
sys.path.insert(0, str(ROOT / "v2" / "submit" / "model"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_lib import CatalogIndex, is_hangul_name, make_training_pairs, predict_ids  # noqa: E402
from eval_baseline import SEED, split  # noqa: E402
from hangul_matcher import (  # noqa: E402
    DIGIT_BONUS, GAP_PENALTY, TONNAGE_WINDOW, HangulMatcher, _split_digits,
)
from phonetic import hangul_key  # noqa: E402


def rank_hangul(matcher: HangulMatcher, row: dict) -> dict:
    """Re-run the v1 scoring and return diagnostics for one row."""
    letters, digits = _split_digits(hangul_key(row["vessel_name"]))
    gap = matcher._tonnage_gap(row)
    idx = np.flatnonzero(gap <= TONNAGE_WINDOW)
    sim = np.maximum(
        process.cdist([letters], [matcher.letters_plain[i] for i in idx], scorer=Levenshtein.normalized_similarity)[0],
        process.cdist([letters], [matcher.letters_spelled[i] for i in idx], scorer=Levenshtein.normalized_similarity)[0],
    )
    score = sim + DIGIT_BONUS * (matcher.digits[idx] == digits) - GAP_PENALTY * gap[idx]
    order = np.argsort(-score, kind="stable")
    ids = [matcher.ids[idx[o]] for o in order]
    true = row["target_vessel_id"]
    rank = ids.index(true) if true in ids else -1
    best = idx[order[0]]
    info = {
        "rank": rank, "n_candidates": len(idx), "query_key": letters,
        "pred_id": ids[0], "pred_score": score[order[0]], "pred_sim": sim[order[0]],
        "pred_gap": gap[best],
    }
    if rank >= 0:
        info.update(true_score=score[order[rank]], true_sim=sim[order[rank]], true_gap=gap[idx[order[rank]]])
    return info


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", encoding="utf-8-sig")
    catalog = pd.read_csv(DATA / "vessel_catalog.csv", encoding="utf-8-sig")
    cat = catalog.set_index("vessel_id")
    matcher = HangulMatcher(catalog)

    # ---------------- Hangul ----------------
    hangul = train[train["vessel_name"].map(is_hangul_name)].reset_index(drop=True)
    rows = []
    for row in hangul.to_dict("records"):
        info = rank_hangul(matcher, row)
        info.update(row)
        rows.append(info)
    h = pd.DataFrame(rows)
    h["true_name"] = h["target_vessel_id"].map(cat["vessel_name"])
    h["pred_name"] = h["pred_id"].map(cat["vessel_name"])
    for col in ("flag_name", "vessel_type", "gross_tonnage"):
        src = {"flag_name": "flag_name", "vessel_type": "vessel_type", "gross_tonnage": "gross_tonnage"}[col]
        h[f"true_{col}"] = h["target_vessel_id"].map(cat[src])
        h[f"pred_{col}"] = h["pred_id"].map(cat[src])

    wrong = h[h["rank"] != 0]
    print(f"=== Hangul: {len(h)} rows, accuracy {np.mean(h['rank'] == 0):.4f}, errors {len(wrong)}")
    print("rank of answer among errors:",
          Counter(pd.cut(wrong["rank"], [-2, -1, 1, 2, 5, 20, 10**6],
                         labels=["outside window", "2nd", "3rd", "4-5th", "6-20th", ">20th"])))
    lost = wrong[wrong["rank"] > 0]
    print(f"answer in candidates but lost: {len(lost)}")
    print(f"  answer has lower name similarity than winner: {(lost['true_sim'] < lost['pred_sim']).sum()}")
    print(f"  same name similarity, lost on tonnage/digits:  {(lost['true_sim'] == lost['pred_sim']).sum()}")
    print(f"  higher similarity but lost on tonnage/digits:  {(lost['true_sim'] > lost['pred_sim']).sum()}")
    print(f"  exact tonnage match for answer: {(lost['true_gap'] == 0).mean():.2f}, for winner: {(lost['pred_gap'] == 0).mean():.2f}")

    # Flag / type: build Korean->English co-occurrence from correctly matched train rows (all train, not test)
    full = train.assign(cat_flag=train["target_vessel_id"].map(cat["flag_name"]),
                        cat_type=train["target_vessel_id"].map(cat["vessel_type"]))
    flag_map = full.dropna(subset=["flag_name"]).groupby("flag_name")["cat_flag"].agg(lambda s: set(s.value_counts().index[:3]))
    type_map = full.groupby("vessel_type")["cat_type"].agg(lambda s: set(s.value_counts().index[:3]))
    def consistent(mapping, ko, en):
        return ko in mapping.index and en in mapping[ko]
    flag_ok = [consistent(flag_map, r.flag_name, r.true_flag_name) and not consistent(flag_map, r.flag_name, r.pred_flag_name)
               for r in lost.itertuples()]
    type_ok = [consistent(type_map, r.vessel_type, r.true_vessel_type) and not consistent(type_map, r.vessel_type, r.pred_vessel_type)
               for r in lost.itertuples()]
    print(f"  errors where flag would separate answer from winner: {sum(flag_ok)}")
    print(f"  errors where vessel type would separate them:        {sum(type_ok)}")
    print(f"  either: {sum(a or b for a, b in zip(flag_ok, type_ok))}")

    print("\n--- sample Hangul errors (query | key | answer | predicted | answer sim/gap | pred sim/gap) ---")
    for r in wrong.sample(min(40, len(wrong)), random_state=0).itertuples():
        print(f"{r.vessel_name} | {r.query_key} | {r.true_name} | {r.pred_name} | "
              f"{getattr(r, 'true_sim', float('nan')):.2f}/{getattr(r, 'true_gap', float('nan')):.3f} | "
              f"{r.pred_sim:.2f}/{r.pred_gap:.3f} | flag {r.flag_name}->{r.true_flag_name} vs {r.pred_flag_name} | "
              f"type {r.vessel_type}->{r.true_vessel_type} vs {r.pred_vessel_type}")

    out = wrong[["vessel_name", "query_key", "true_name", "pred_name", "rank", "n_candidates",
                 "true_sim", "pred_sim", "true_gap", "pred_gap", "flag_name", "true_flag_name",
                 "pred_flag_name", "vessel_type", "true_vessel_type", "pred_vessel_type"]]
    out.to_csv(Path(__file__).with_name("v2_hangul_errors.csv"), index=False, encoding="utf-8-sig")

    # ---------------- Missing tonnage stress test ----------------
    print("\n=== Stress test: Hangul rows with tonnage removed")
    sample = hangul.sample(200, random_state=1)
    stripped = sample.assign(gross_tonnage=np.nan, international_gross_tonnage=np.nan)
    acc = np.mean([matcher.predict(r) == r["target_vessel_id"] for r in stripped.to_dict("records")])
    print(f"accuracy without tonnage: {acc:.4f} (n=200)")

    # ---------------- Non-Hangul ----------------
    index = CatalogIndex(catalog)
    fit, valid = split(train, "group")
    x, y, _ = make_training_pairs(fit, index)
    model = RandomForestClassifier(n_estimators=60, max_depth=12, min_samples_leaf=10,
                                   class_weight="balanced_subsample", n_jobs=4, random_state=SEED).fit(x, y)
    non = valid[~valid["vessel_name"].map(is_hangul_name)].reset_index(drop=True)
    pred = predict_ids(model, non, index)
    non = non.assign(pred_id=pred)
    bad = non[non["pred_id"] != non["target_vessel_id"]]
    recall = np.mean([index.id_to_index[r["target_vessel_id"]] in index.candidates(r) for r in bad.to_dict("records")])
    print(f"\n=== Non-Hangul (group split): {len(non)} rows, errors {len(bad)}, "
          f"answer retrieved for {recall:.2f} of errors")
    for r in bad.head(30).itertuples():
        print(f"{r.vessel_name} (GT {r.gross_tonnage}) | answer {cat.loc[r.target_vessel_id, 'vessel_name']} "
              f"(GT {cat.loc[r.target_vessel_id, 'gross_tonnage']}) | pred {cat.loc[r.pred_id, 'vessel_name']} "
              f"(GT {cat.loc[r.pred_id, 'gross_tonnage']})")


if __name__ == "__main__":
    main()
