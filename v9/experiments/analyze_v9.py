"""Out-of-fold error analysis for v9 (Hangul), in the submitted setting and the test-like setting.

Same protocol as v8/experiments/eval_translit.py (vessel-grouped 5-fold, nested
out-of-fold transliteration features). Prints every remaining error with the
answer's and the winner's key signals, and saves the per-row top-5 to
v9/results/v9_oof_<setting>.jsonl for later re-ranking experiments.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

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
from train import build_dataset, build_dataset_oof, fit, set_translit  # noqa: E402

F = {n: i for i, n in enumerate(hr.FEATURE_NAMES)}
SHOW = ("cons_sim_best", "digits_match", "translit_logprob", "rev_logprob", "gap_min", "flag_prob", "type_prob")


def run(train, catalog, setting: str, out_dir: Path) -> None:
    cat = catalog.set_index("vessel_id")
    names = cat["vessel_name"]
    hangul = train[train["vessel_name"].map(is_hangul_name)].reset_index(drop=True)
    featurizer = hr.HangulFeaturizer(catalog, hr.build_tables(train, catalog))
    records = []
    for fit_idx, val_idx in GroupKFold(5).split(hangul, groups=hangul["target_vessel_id"]):
        fit_rows = hangul.loc[fit_idx]
        held = set(hangul.loc[val_idx, "target_vessel_id"])
        featurizer.tables = hr.build_tables(train[~train["target_vessel_id"].isin(held)], catalog)
        model = fit(*[d for i, d in enumerate(build_dataset_oof(fit_rows, featurizer, names)) if i != 3])
        set_translit(featurizer, fit_rows, names)
        val = hangul.loc[val_idx]
        xs, _, _, pools, _ = build_dataset(val, featurizer)
        for row, x, pool in zip(val.to_dict("records"), xs, pools):
            scores = model.predict(x)
            order = np.argsort(-scores, kind="stable")
            rec = {"sample_id": row["sample_id"], "query": row["vessel_name"], "target": row["target_vessel_id"],
                   "target_name": names[row["target_vessel_id"]],
                   "candidates": [{"vessel_id": pool[i], "name": names[pool[i]], "ranker_score": float(scores[i])}
                                  for i in order[:5]]}
            win = order[0]
            t = pool.index(row["target_vessel_id"]) if row["target_vessel_id"] in pool else None
            rec["signals"] = {k: (round(float(x[t, F[k]]), 2) if t is not None else None, round(float(x[win, F[k]]), 2))
                              for k in SHOW}
            records.append(rec)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"v9_oof_{setting}.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    wrong = [r for r in records if r["candidates"][0]["vessel_id"] != r["target"]]
    print(f"\n[{setting}] top-1 {1 - len(wrong) / len(records):.4f}, errors {len(wrong)} "
          f"({len({r['target'] for r in wrong})} vessels)")
    print("  query | answer | predicted | rank | signals (answer, winner)")
    seen = set()
    for r in wrong:
        if r["target"] in seen:
            continue
        seen.add(r["target"])
        ids = [c["vessel_id"] for c in r["candidates"]]
        rank = ids.index(r["target"]) + 1 if r["target"] in ids else ">5"
        sig = " ".join(f"{k}={a}/{b}" for k, (a, b) in r["signals"].items())
        print(f"  {r['query']} | {r['target_name']} | {r['candidates'][0]['name']} | {rank} | {sig}")


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", encoding="utf-8-sig")
    catalog = pd.read_csv(DATA / "vessel_catalog.csv", encoding="utf-8-sig")
    out_dir = ROOT / "v9" / "results"
    run(train, catalog, "rules_v4", out_dir)
    if "--v2" in sys.argv:
        use_v2_rules()
        run(train, catalog, "rules_v2", out_dir)


if __name__ == "__main__":
    main()
