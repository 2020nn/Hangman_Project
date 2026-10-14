"""v4 Hangul matcher: candidate generation + pairwise features + LightGBM ranker.

v4 changes from v3: the hand-made pre-score is used only to shortlist candidates
and is no longer a ranker feature (the v3 ranker leaned on it and ignored better
signals); keep-R and TH/CH-exception phonetic keys, and pinyin rules. (A vowel-aware key was tried
and dropped: it hurt accuracy in repeated grouped CV.)

Everything here is computed from one query row, the official catalog, and
lookup tables learned from train.csv only, so predictions are row independent.

Pipeline for one Hangul query row:
  1. Candidates: catalog vessels within a relative tonnage window, plus vessels
     whose phonetic key matches exactly (even outside the window). Without
     tonnage, the whole catalog is searched by phonetic similarity.
  2. Pre-rank candidates with the v2 heuristic score and keep the top TOP_K.
  3. Compute pairwise features and score them with a LightGBM ranker.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
import re

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import JaroWinkler, Levenshtein
from rapidfuzz import fuzz
from unidecode import unidecode

from baseline_lib import positive_float
from phonetic import english_key, hangul_key

TONNAGE_WINDOW = 0.06
NO_TONNAGE_POOL = 300
TOP_K = 40

FEATURE_NAMES = (
    "cons_sim", "cons_sim_spelled", "cons_sim_keep_r", "cons_sim_alt", "cons_sim_best", "cons_sim_minus_best",
    "cons_len_query", "cons_len_cand", "cons_exact",
    "roman_lev", "roman_jw", "roman_partial", "roman_token_sort", "roman_first_token_jw",
    "digits_query", "digits_cand", "digits_match",
    "tokens_query", "tokens_cand",
    "gap_gt", "gap_igt", "gap_min", "gap_exact", "gap_rank", "tonnage_missing",
    "flag_missing", "flag_prob", "flag_is_top",
    "type_prob", "type_is_top",
    "n_candidates",
)


def _split_digits(key: str) -> tuple[str, str]:
    return re.sub(r"\d", "", key), "".join(re.findall(r"\d+", key))


def _roman(text: str) -> str:
    """Lower-case Latin letters/digits/spaces; Hangul is romanized by Unidecode."""
    text = re.sub(r"제\s*(\d+)", r"\1", str(text))
    text = re.sub(r"호$", "", text.strip())
    text = unidecode(text).lower()
    text = re.sub(r"\bno\.?\s*(\d+)", r"\1", text)
    return " ".join(re.findall(r"[a-z0-9]+", text))


# --------------------------------------------------------------------------- tables
def build_tables(train: pd.DataFrame, catalog: pd.DataFrame) -> dict:
    """Korean flag / vessel type -> English catalog value probabilities, from train only."""
    cat = catalog.set_index("vessel_id")
    joined = train.assign(cat_flag=train["target_vessel_id"].map(cat["flag_name"]),
                          cat_type=train["target_vessel_id"].map(cat["vessel_type"]))
    tables = {}
    for query_col, cat_col, name in (("flag_name", "cat_flag", "flag"), ("vessel_type", "cat_type", "type")):
        counts: dict[str, Counter] = defaultdict(Counter)
        for ko, en in joined[[query_col, cat_col]].dropna().itertuples(index=False):
            counts[str(ko)][str(en)] += 1
        tables[name] = {
            ko: {en: n / sum(c.values()) for en, n in c.items()} for ko, c in counts.items()
        }
    return tables


def save_tables(tables: dict, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(tables, f, ensure_ascii=False, sort_keys=True)


def load_tables(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- features
class HangulFeaturizer:
    def __init__(self, catalog: pd.DataFrame, tables: dict) -> None:
        catalog = catalog.reset_index(drop=True)
        self.tables = tables
        self.ids = catalog["vessel_id"].astype(str).tolist()
        names = catalog["vessel_name"].astype(str).tolist()
        plain = [_split_digits(english_key(n)) for n in names]
        spelled = [_split_digits(english_key(n, spell_initialisms=True)) for n in names]
        keep_r = [_split_digits(english_key(n, keep_r=True)) for n in names]
        alt = [_split_digits(english_key(n, alt=True)) for n in names]
        self.cons_plain = [p[0] for p in plain]
        self.cons_spelled = [s[0] for s in spelled]
        self.cons_keep_r = [k[0] for k in keep_r]
        self.cons_alt = [a[0] for a in alt]
        self.digits = np.array([p[1] for p in plain], dtype=object)
        self.roman = [_roman(n) for n in names]
        self.n_tokens = np.array([len(r.split()) for r in self.roman])
        self.flag = catalog["flag_name"].astype(str).tolist()
        self.vtype = catalog["vessel_type"].astype(str).tolist()
        self.gt = pd.to_numeric(catalog["gross_tonnage"], errors="coerce").to_numpy(dtype=float)
        self.by_key: dict[str, list[int]] = defaultdict(list)
        for i, (p, s, k, a) in enumerate(zip(plain, spelled, keep_r, alt)):
            for key in {p[0] + p[1], s[0] + s[1], k[0] + k[1], a[0] + a[1]}:
                if key:
                    self.by_key[key].append(i)

    # ---- step 1 + 2
    def candidates(self, row: dict) -> tuple[np.ndarray, dict]:
        letters, digits = _split_digits(hangul_key(row.get("vessel_name", "")))
        values = [v for v in (positive_float(row.get("gross_tonnage")),
                              positive_float(row.get("international_gross_tonnage"))) if v is not None]
        if values:
            gaps = np.stack([np.nan_to_num(np.abs(self.gt - v) / np.maximum(self.gt, v), nan=9.0) for v in values])
            gap = gaps.min(axis=0)
            pool = np.flatnonzero(gap <= TONNAGE_WINDOW)
            pool = np.union1d(pool, self.by_key.get(letters + digits, [])).astype(int)
        else:
            gaps = None
            gap = np.zeros(len(self.ids))
            sims = process.cdist([letters], self.cons_plain, scorer=Levenshtein.normalized_similarity, workers=1)[0]
            pool = np.argsort(-sims, kind="stable")[:NO_TONNAGE_POOL]
            pool = np.union1d(pool, self.by_key.get(letters + digits, [])).astype(int)
        if len(pool) == 0:
            pool = np.argsort(gap, kind="stable")[:NO_TONNAGE_POOL]
        sim_p = process.cdist([letters], [self.cons_plain[i] for i in pool], scorer=Levenshtein.normalized_similarity, workers=1)[0]
        sim_s = process.cdist([letters], [self.cons_spelled[i] for i in pool], scorer=Levenshtein.normalized_similarity, workers=1)[0]
        sim_r = process.cdist([letters], [self.cons_keep_r[i] for i in pool], scorer=Levenshtein.normalized_similarity, workers=1)[0]
        sim_a = process.cdist([letters], [self.cons_alt[i] for i in pool], scorer=Levenshtein.normalized_similarity, workers=1)[0]
        digit_match = (self.digits[pool] == digits).astype(float)
        heuristic = np.max([sim_p, sim_s, sim_r, sim_a], axis=0) + 0.3 * digit_match - 0.5 * np.minimum(gap[pool], 1.0) + 0.2 * (gap[pool] == 0)
        order = np.argsort(-heuristic, kind="stable")[:TOP_K]
        ctx = {
            "letters": letters, "digits": digits, "pool": pool[order],
            "sim_p": sim_p[order], "sim_s": sim_s[order], "sim_r": sim_r[order], "sim_a": sim_a[order], "digit_match": digit_match[order],
            "heuristic": heuristic[order], "gap": gap[pool[order]],
            "gaps": None if gaps is None else gaps[:, pool[order]], "n_values": len(values),
        }
        return pool[order], ctx

    # ---- step 3
    def features(self, row: dict, ctx: dict) -> np.ndarray:
        pool = ctx["pool"]
        n = len(pool)
        query_roman = _roman(row.get("vessel_name", ""))
        cand_roman = [self.roman[i] for i in pool]
        roman_lev = process.cdist([query_roman.replace(" ", "")], [c.replace(" ", "") for c in cand_roman],
                                  scorer=Levenshtein.normalized_similarity, workers=1)[0]
        roman_jw = process.cdist([query_roman.replace(" ", "")], [c.replace(" ", "") for c in cand_roman],
                                 scorer=JaroWinkler.similarity, workers=1)[0]
        roman_partial = process.cdist([query_roman], cand_roman, scorer=fuzz.partial_ratio, workers=1)[0] / 100
        roman_tsort = process.cdist([query_roman], cand_roman, scorer=fuzz.token_sort_ratio, workers=1)[0] / 100
        first = query_roman.split()[0] if query_roman else ""
        roman_first = process.cdist([first], [c.split()[0] if c else "" for c in cand_roman],
                                    scorer=JaroWinkler.similarity, workers=1)[0]

        cons_best = np.max([ctx["sim_p"], ctx["sim_s"], ctx["sim_r"], ctx["sim_a"]], axis=0)
        gap = ctx["gap"]
        if ctx["gaps"] is not None:
            gap_gt = ctx["gaps"][0]
            gap_igt = ctx["gaps"][-1]
        else:
            gap_gt = gap_igt = np.full(n, 9.0)
        tonnage_missing = float(ctx["n_values"] == 0)

        flag_q = row.get("flag_name")
        flag_missing = float(not isinstance(flag_q, str))
        flag_table = self.tables["flag"].get(flag_q, {}) if isinstance(flag_q, str) else {}
        flag_top = max(flag_table, key=flag_table.get) if flag_table else None
        type_table = self.tables["type"].get(str(row.get("vessel_type")), {})
        type_top = max(type_table, key=type_table.get) if type_table else None

        gap_rank = np.argsort(np.argsort(gap if ctx["n_values"] else np.zeros(n), kind="stable"), kind="stable")
        tokens_q = len(query_roman.split())

        columns = [
            ctx["sim_p"], ctx["sim_s"], ctx["sim_r"], ctx["sim_a"], cons_best, cons_best - cons_best.max(),
            np.full(n, len(ctx["letters"])), np.array([len(self.cons_plain[i]) for i in pool]),
            np.array([float(self.cons_plain[i] == ctx["letters"] or self.cons_spelled[i] == ctx["letters"]) for i in pool]),
            roman_lev, roman_jw, roman_partial, roman_tsort, roman_first,
            np.full(n, float(bool(ctx["digits"]))), np.array([float(bool(self.digits[i])) for i in pool]), ctx["digit_match"],
            np.full(n, tokens_q), self.n_tokens[pool],
            np.minimum(gap_gt, 9.0), np.minimum(gap_igt, 9.0), np.minimum(gap, 9.0),
            (gap == 0).astype(float) * (1 - tonnage_missing), gap_rank, np.full(n, tonnage_missing),
            np.full(n, flag_missing), np.array([flag_table.get(self.flag[i], 0.0) for i in pool]),
            np.array([float(self.flag[i] == flag_top) for i in pool]),
            np.array([type_table.get(self.vtype[i], 0.0) for i in pool]),
            np.array([float(self.vtype[i] == type_top) for i in pool]),
            np.full(n, n),
        ]
        return np.column_stack(columns).astype(np.float32)


class HangulRanker:
    """Inference wrapper: featurizer + trained LightGBM booster."""

    def __init__(self, catalog: pd.DataFrame, tables: dict, booster) -> None:
        self.featurizer = HangulFeaturizer(catalog, tables)
        self.booster = booster

    def rank(self, row: dict, top_k: int = 5) -> tuple[list[str], np.ndarray]:
        """v7: the top_k candidate ids and their ranker scores, best first."""
        pool, ctx = self.featurizer.candidates(row)
        scores = self.booster.predict(self.featurizer.features(row, ctx))
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [self.featurizer.ids[pool[i]] for i in order], scores[order]

    def predict(self, row: dict) -> str:
        return self.rank(row, top_k=1)[0][0]
