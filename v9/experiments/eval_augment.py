"""Augmentation: add tonnage-free copies of the Hangul training rows so the ranker
learns the no-tonnage case (train has no Hangul rows without tonnage).

Vessel-grouped 5-fold; held-out rows scored with and without tonnage.
Baseline (v9) numbers from eval_no_tonnage.py: 99.50% / 96.22%.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dacon" / "data"
sys.path.insert(0, str(ROOT / "v9" / "submit" / "model"))
sys.path.insert(0, str(ROOT / "v9"))
import hangul_ranker as hr  # noqa: E402
from baseline_lib import is_hangul_name  # noqa: E402
from train import build_dataset, build_dataset_oof, fit, set_translit  # noqa: E402


def augmented(rows: pd.DataFrame) -> pd.DataFrame:
    """The rows plus a copy of each without tonnage (sample ids made unique)."""
    copy = rows.assign(gross_tonnage=np.nan, international_gross_tonnage=np.nan,
                       sample_id=rows["sample_id"].astype(str) + "_notonnage")
    return pd.concat([rows, copy], ignore_index=True)


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", encoding="utf-8-sig")
    catalog = pd.read_csv(DATA / "vessel_catalog.csv", encoding="utf-8-sig")
    names = catalog.set_index("vessel_id")["vessel_name"]
    hangul = train[train["vessel_name"].map(is_hangul_name)].reset_index(drop=True)
    featurizer = hr.HangulFeaturizer(catalog, hr.build_tables(train, catalog))
    results = {"with tonnage": [], "tonnage removed": []}
    for fit_idx, val_idx in GroupKFold(5).split(hangul, groups=hangul["target_vessel_id"]):
        held = set(hangul.loc[val_idx, "target_vessel_id"])
        featurizer.tables = hr.build_tables(train[~train["target_vessel_id"].isin(held)], catalog)
        model = fit(*[d for i, d in enumerate(build_dataset_oof(augmented(hangul.loc[fit_idx]), featurizer, names)) if i != 3])
        set_translit(featurizer, hangul.loc[fit_idx], names)
        val = hangul.loc[val_idx]
        for label, rows in (("with tonnage", val),
                            ("tonnage removed", val.assign(gross_tonnage=np.nan, international_gross_tonnage=np.nan))):
            xs, _, _, pools, _ = build_dataset(rows, featurizer)
            for x, pool, target in zip(xs, pools, rows["target_vessel_id"]):
                results[label].append(pool[int(np.argmax(model.predict(x)))] == target)
        print(f"fold done: {len(results['with tonnage'])} rows", flush=True)
    for label, ok in results.items():
        print(f"{label:16s}: top-1 {np.mean(ok):.4f}")


if __name__ == "__main__":
    main()
