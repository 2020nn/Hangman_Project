"""Export the v6 Hangul ranker's top-K candidates for every Hangul train row (out of fold).

The Colab notebook re-scores these candidates with an LLM, so it does not need
the ranker or the catalog. Two settings are exported:

  rules_v4 : the submitted phonetic rules (v4/v6). Their CV accuracy is optimistic
             because the rules were written after inspecting training errors.
  rules_v2 : the phonetic rules from before any error analysis. Their CV accuracy
             (~96.8%) is close to the test estimate (~96%), so this setting shows
             how much an LLM fixes on name patterns the rules do not cover.

Usage:
    python v7/experiments/export_candidates.py --out v7/colab_data
Outputs (git-ignored: they contain train rows): candidates_rules_v4.jsonl, candidates_rules_v2.jsonl
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dacon" / "data"
sys.path.insert(0, str(ROOT / "v6" / "submit" / "model"))
sys.path.insert(0, str(ROOT / "v6"))
import hangul_ranker as hr  # noqa: E402
from baseline_lib import is_hangul_name  # noqa: E402
from train import build_dataset, fit  # noqa: E402

TOP_K = 5


def use_v2_rules() -> None:
    spec = importlib.util.spec_from_file_location("phonetic_v2", ROOT / "v2" / "submit" / "model" / "phonetic.py")
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    hr.hangul_key = v2.hangul_key
    hr.english_key = lambda n, spell_initialisms=False, keep_r=False, alt=False: v2.english_key(n, spell_initialisms)


def export(train: pd.DataFrame, catalog: pd.DataFrame, path: Path) -> None:
    names = catalog.set_index("vessel_id")["vessel_name"]
    hangul = train[train["vessel_name"].map(is_hangul_name)].reset_index(drop=True)
    featurizer = hr.HangulFeaturizer(catalog, hr.build_tables(train, catalog))
    records = []
    for fold, (fit_idx, val_idx) in enumerate(GroupKFold(5).split(hangul, groups=hangul["target_vessel_id"])):
        held = set(hangul.loc[val_idx, "target_vessel_id"])
        featurizer.tables = hr.build_tables(train[~train["target_vessel_id"].isin(held)], catalog)
        model = fit(*[d for i, d in enumerate(build_dataset(hangul.loc[fit_idx], featurizer)) if i != 3])
        for row in hangul.loc[val_idx].to_dict("records"):
            pool, ctx = featurizer.candidates(row)
            scores = model.predict(featurizer.features(row, ctx))
            order = np.argsort(-scores, kind="stable")[:TOP_K]
            ids = [featurizer.ids[pool[i]] for i in order]
            records.append({
                "sample_id": row["sample_id"], "fold": fold, "query": row["vessel_name"],
                "flag": row["flag_name"] if isinstance(row["flag_name"], str) else None,
                "vessel_type": row["vessel_type"], "target": row["target_vessel_id"],
                "target_name": names[row["target_vessel_id"]],
                "candidates": [{"vessel_id": i, "name": names[i], "ranker_score": float(scores[o])}
                               for i, o in zip(ids, order)],
            })
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    top1 = np.mean([r["candidates"][0]["vessel_id"] == r["target"] for r in records])
    in_k = np.mean([r["target"] in {c["vessel_id"] for c in r["candidates"]} for r in records])
    print(f"{path.name}: {len(records)} rows, ranker top-1 {top1:.4f}, answer in top-{TOP_K} {in_k:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="v7/colab_data")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(DATA / "train.csv", encoding="utf-8-sig")
    catalog = pd.read_csv(DATA / "vessel_catalog.csv", encoding="utf-8-sig")
    export(train, catalog, out / "candidates_rules_v4.jsonl")
    use_v2_rules()
    export(train, catalog, out / "candidates_rules_v2.jsonl")


if __name__ == "__main__":
    main()
