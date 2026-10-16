"""Validate v8 end to end on the same holdouts as v1-v7, and check row independence.

Both rankers and the lookup tables are retrained on the training part of each split.
"""

from pathlib import Path
import sys
import time

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "dacon" / "data"
sys.path.insert(0, str(ROOT / "v8" / "submit" / "model"))
sys.path.insert(0, str(ROOT / "v8"))
sys.path.insert(0, str(ROOT / "v2" / "experiments"))
sys.path.append(str(ROOT / "v6"))   # train_latin only; v8 train.py must take precedence
from baseline_lib import is_hangul_name, local_weighted_accuracy  # noqa: E402
from eval_baseline import split  # noqa: E402
from hangul_ranker import HangulFeaturizer, HangulRanker, build_tables  # noqa: E402
from latin_ranker import LatinFeaturizer, LatinRanker  # noqa: E402
import train as hangul_train  # noqa: E402
import train_latin  # noqa: E402


def predict(hangul: HangulRanker, latin: LatinRanker, rows: pd.DataFrame) -> list[str]:
    return [hangul.predict(r) if is_hangul_name(r.get("vessel_name")) else latin.predict(r)
            for r in rows.to_dict("records")]


def main() -> None:
    train = pd.read_csv(DATA / "train.csv", encoding="utf-8-sig")
    catalog = pd.read_csv(DATA / "vessel_catalog.csv", encoding="utf-8-sig")

    for scheme in ("random", "group"):
        fit_rows, valid = split(train, scheme)
        tables = build_tables(fit_rows, catalog)
        is_h = fit_rows["vessel_name"].map(is_hangul_name)

        hf = HangulFeaturizer(catalog, tables)
        hangul = HangulRanker.__new__(HangulRanker)
        hangul.featurizer = hf
        names = catalog.set_index("vessel_id")["vessel_name"]
        hangul.booster = hangul_train.fit(*[d for i, d in enumerate(hangul_train.build_dataset_oof(fit_rows[is_h], hf, names)) if i != 3]).booster_
        hf.translit = hangul_train.fit_translit(fit_rows[is_h], names)

        lf = LatinFeaturizer(catalog, tables, workers=-1)
        latin = LatinRanker.__new__(LatinRanker)
        latin.featurizer = lf
        latin.booster = train_latin.fit(*[d for i, d in enumerate(train_latin.build_dataset(fit_rows[~is_h], lf)) if i != 3]).booster_

        start = time.time()
        predictions = predict(hangul, latin, valid)
        print(f"[{scheme}] valid={len(valid)} predict {time.time() - start:.1f}s")
        for key, value in local_weighted_accuracy(valid, predictions).items():
            print(f"  {key:22s} {value:.4f}")

        reference = dict(zip(valid["sample_id"], predictions))
        shuffled = valid.sample(frac=1, random_state=7).reset_index(drop=True)
        same = all(reference[s] == p for s, p in zip(shuffled["sample_id"], predict(hangul, latin, shuffled)))
        singles = valid.sample(50, random_state=3)
        same &= all(reference[r["sample_id"]] == predict(hangul, latin, singles.iloc[[i]])[0]
                    for i, r in enumerate(singles.to_dict("records")))
        print(f"  row_independent        {same}")


if __name__ == "__main__":
    main()
