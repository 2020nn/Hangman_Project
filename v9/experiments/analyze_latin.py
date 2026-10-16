"""Out-of-fold errors of the v6 non-Hangul ranker (vessel-grouped 5-fold, as in v6/train_latin.py)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dacon" / "data"
sys.path.insert(0, str(ROOT / "v6" / "submit" / "model"))
sys.path.insert(0, str(ROOT / "v6"))
from baseline_lib import is_hangul_name  # noqa: E402
from hangul_ranker import build_tables  # noqa: E402
from latin_ranker import LatinFeaturizer  # noqa: E402
from train_latin import build_dataset, fit  # noqa: E402


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", encoding="utf-8-sig")
    catalog = pd.read_csv(DATA / "vessel_catalog.csv", encoding="utf-8-sig")
    cat = catalog.set_index("vessel_id")
    latin = train[~train["vessel_name"].map(is_hangul_name)].reset_index(drop=True)
    featurizer = LatinFeaturizer(catalog, build_tables(train, catalog), workers=-1)
    wrong = []
    total = 0
    for fit_idx, val_idx in GroupKFold(5).split(latin, groups=latin["target_vessel_id"]):
        held = set(latin.loc[val_idx, "target_vessel_id"])
        featurizer.tables = build_tables(train[~train["target_vessel_id"].isin(held)], catalog)
        model = fit(*[d for i, d in enumerate(build_dataset(latin.loc[fit_idx], featurizer)) if i != 3])
        val = latin.loc[val_idx]
        xs, _, _, pools, found = build_dataset(val, featurizer)
        for row, x, pool, ok in zip(val.to_dict("records"), xs, pools, found):
            total += 1
            scores = model.predict(x)
            order = np.argsort(-scores, kind="stable")
            if pool[order[0]] != row["target_vessel_id"]:
                rank = [pool[i] for i in order].index(row["target_vessel_id"]) + 1 if ok else None
                wrong.append((row["vessel_name"], row["gross_tonnage"], row["flag_name"], row["vessel_type"],
                              cat.loc[row["target_vessel_id"], "vessel_name"], cat.loc[row["target_vessel_id"], "gross_tonnage"],
                              cat.loc[pool[order[0]], "vessel_name"], cat.loc[pool[order[0]], "gross_tonnage"], rank))
    print(f"non-Hangul OOF: {total} rows, accuracy {1 - len(wrong) / total:.4f}, errors {len(wrong)}")
    for w in wrong:
        print(f"  {w[0]} (GT {w[1]}, {w[2]}, {w[3]}) | answer {w[4]} (GT {w[5]}) | picked {w[6]} (GT {w[7]}) | answer rank {w[8]}")


if __name__ == "__main__":
    main()
