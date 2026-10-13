"""Row-independent matcher for Hangul vessel names.

Candidates are catalog vessels whose gross tonnage lies within a relative window
of the query tonnage; they are ranked by similarity of phonetic consonant keys
(see phonetic.py), a digit match bonus and a small tonnage-gap penalty.
Only the official catalog is indexed.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from baseline_lib import positive_float
from phonetic import english_key, hangul_key

TONNAGE_WINDOW = 0.06
DIGIT_BONUS = 0.3
GAP_PENALTY = 0.5


def _split_digits(key: str) -> tuple[str, str]:
    return re.sub(r"\d", "", key), "".join(re.findall(r"\d+", key))


class HangulMatcher:
    def __init__(self, catalog: pd.DataFrame) -> None:
        catalog = catalog.reset_index(drop=True)
        self.ids = catalog["vessel_id"].astype(str).tolist()
        plain = [_split_digits(english_key(n)) for n in catalog["vessel_name"]]
        spelled = [_split_digits(english_key(n, spell_initialisms=True)) for n in catalog["vessel_name"]]
        self.letters_plain = [p[0] for p in plain]
        self.letters_spelled = [s[0] for s in spelled]
        self.digits = np.array([p[1] for p in plain], dtype=object)
        self.gt = pd.to_numeric(catalog["gross_tonnage"], errors="coerce").to_numpy(dtype=float)

    def _tonnage_gap(self, row: dict) -> np.ndarray | None:
        values = [v for v in (positive_float(row.get("gross_tonnage")),
                              positive_float(row.get("international_gross_tonnage"))) if v is not None]
        if not values:
            return None
        gaps = [np.abs(self.gt - v) / np.maximum(self.gt, v) for v in values]
        return np.nan_to_num(np.min(gaps, axis=0), nan=9.0)

    def predict(self, row: dict) -> str:
        letters, digits = _split_digits(hangul_key(row.get("vessel_name", "")))
        gap = self._tonnage_gap(row)
        if gap is None:
            idx = np.arange(len(self.ids))
            gap = np.zeros(len(self.ids))
        else:
            idx = np.flatnonzero(gap <= TONNAGE_WINDOW)
            if len(idx) == 0:
                idx = np.argsort(gap, kind="stable")[:200]
        sim = np.maximum(
            process.cdist([letters], [self.letters_plain[i] for i in idx],
                          scorer=Levenshtein.normalized_similarity)[0],
            process.cdist([letters], [self.letters_spelled[i] for i in idx],
                          scorer=Levenshtein.normalized_similarity)[0],
        )
        score = sim + DIGIT_BONUS * (self.digits[idx] == digits) - GAP_PENALTY * gap[idx]
        return self.ids[idx[int(np.argmax(score))]]
