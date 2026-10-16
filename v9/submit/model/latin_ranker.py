"""v6 matcher for non-Hangul (Latin-script) vessel names.

v1-v5 used the organizer's RandomForest for these names. In vessel-grouped CV
87% of its errors were retrieval misses: short names with a transposed or
dropped letter (SOALNA = Solana, EALOR = Ealdor) and tonnage a few percent off,
which character 3-grams and nearest-tonnage lookup cannot find.

v9: renamed vessels often keep their own name and change only the operator
prefix (HAFNIA MERLIN = BW Merlin, BOW SUCCESS = Fairchem Success). Vessels that
share a name word with the query and have nearly the same tonnage are added as
candidates, and shared-word features are added.

Pipeline for one query row (row independent; catalog + train-derived tables only):
  1. Candidates: top names in the whole catalog by OSA similarity (a transposition
     counts as one edit) + top names within a tonnage window + the baseline candidates.
  2. Pairwise features scored by a LightGBM ranker.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler, Levenshtein, OSA

from baseline_lib import CatalogIndex, normalize_name, positive_float

GLOBAL_TOP = 30
TOKEN_TONNAGE_WINDOW = 0.03   # v9: shared-word candidates must be this close in tonnage
TOKEN_MIN_LEN = 3
WINDOW_TOP = 20
TONNAGE_WINDOW = 0.12

FEATURE_NAMES = (
    "osa_sim", "osa_sim_minus_best", "osa_rank", "lev_sim", "jw_sim", "indel_ratio",
    "token_sort", "token_set", "partial_ratio", "prefix_ratio", "name_exact",
    "len_query", "len_cand", "len_diff",
    "digits_query", "digits_cand", "digits_match",
    "gap_gt", "gap_igt", "gap_min", "gap_exact", "gap_rank", "tonnage_missing", "cand_tonnage_missing",
    "flag_missing", "flag_prob", "flag_is_top", "type_prob", "type_is_top",
    "n_candidates",
    "shared_tokens", "shared_token_ratio", "last_token_match", "first_token_match",
)


def _digits(name: str) -> str:
    return "".join(ch for ch in name if ch.isdigit())


def _spaced(value: object) -> str:
    """Upper-case words for token-based scorers."""
    return " ".join("".join(ch if ch.isalnum() else " " for ch in str(value).upper()).split())


class LatinFeaturizer:
    def __init__(self, catalog: pd.DataFrame, tables: dict, workers: int = 1) -> None:
        catalog = catalog.reset_index(drop=True)
        self.tables = tables
        self.workers = workers          # threads for the full-catalog search; results do not depend on it
        self.index = CatalogIndex(catalog)
        self.ids = self.index.ids
        self.names = self.index.names                      # normalized: upper-case alphanumerics
        self.spaced = [_spaced(n) for n in catalog["vessel_name"]]
        self.digits = np.array([_digits(n) for n in self.names], dtype=object)
        self.lengths = np.array([len(n) for n in self.names])
        self.flag = catalog["flag_name"].astype(str).tolist()
        self.vtype = catalog["vessel_type"].astype(str).tolist()
        self.gt = self.index.gt
        self.tokens = [s.split() for s in self.spaced]
        self.by_token: dict[str, list[int]] = {}
        for i, words in enumerate(self.tokens):
            for w in set(words):
                if len(w) >= TOKEN_MIN_LEN and not w.isdigit():
                    self.by_token.setdefault(w, []).append(i)

    def candidates(self, row: dict) -> tuple[np.ndarray, dict]:
        query = normalize_name(row.get("vessel_name"))
        values = [v for v in (positive_float(row.get("gross_tonnage")),
                              positive_float(row.get("international_gross_tonnage"))) if v is not None]
        sims = process.cdist([query], self.names, scorer=OSA.normalized_similarity, workers=self.workers)[0]
        pools = [np.argsort(-sims, kind="stable")[:GLOBAL_TOP]]
        if values:
            gaps = np.stack([np.nan_to_num(np.abs(self.gt - v) / np.maximum(self.gt, v), nan=9.0) for v in values])
            gap = gaps.min(axis=0)
            window = np.flatnonzero(gap <= TONNAGE_WINDOW)
            pools.append(window[np.argsort(-sims[window], kind="stable")[:WINDOW_TOP]])
        else:
            gaps, gap = None, np.full(len(self.ids), 9.0)
        pools.append(np.array(self.index.candidates(row), dtype=int))
        if values:                                    # v9: same name word, nearly the same tonnage
            for w in set(_spaced(row.get("vessel_name", "")).split()):
                hits = np.array(self.by_token.get(w, []), dtype=int)
                if len(hits):
                    pools.append(hits[gap[hits] <= TOKEN_TONNAGE_WINDOW])
        pool = np.unique(np.concatenate(pools)).astype(int)        # sorted -> deterministic order
        return pool, {"pool": pool, "query": query, "sims": sims[pool], "gap": gap[pool],
                      "gaps": None if gaps is None else gaps[:, pool], "n_values": len(values)}

    def _token_columns(self, row: dict, pool) -> list[np.ndarray]:
        """v9: shared name words between the query and each candidate."""
        query_words = _spaced(row.get("vessel_name", "")).split()
        stats = np.array([_token_stats(query_words, self.tokens[i]) for i in pool], dtype=float).reshape(-1, 4)
        return [stats[:, k] for k in range(4)]

    def features(self, row: dict, ctx: dict) -> np.ndarray:
        query, pool, osa = ctx["query"], ctx["pool"], ctx["sims"]
        n = len(pool)
        cand_names = [self.names[i] for i in pool]
        lev = process.cdist([query], cand_names, scorer=Levenshtein.normalized_similarity, workers=1)[0]
        jw = process.cdist([query], cand_names, scorer=JaroWinkler.similarity, workers=1)[0]
        indel = process.cdist([query], cand_names, scorer=fuzz.ratio, workers=1)[0] / 100
        query_spaced = _spaced(row.get("vessel_name", ""))
        cand_spaced = [self.spaced[i] for i in pool]
        token_sort = process.cdist([query_spaced], cand_spaced, scorer=fuzz.token_sort_ratio, workers=1)[0] / 100
        token_set = process.cdist([query_spaced], cand_spaced, scorer=fuzz.token_set_ratio, workers=1)[0] / 100
        partial = process.cdist([query], cand_names, scorer=fuzz.partial_ratio, workers=1)[0] / 100
        prefix = np.array([_prefix(query, c) for c in cand_names])

        gap = ctx["gap"]
        if ctx["gaps"] is not None:
            gap_gt, gap_igt = ctx["gaps"][0], ctx["gaps"][-1]
        else:
            gap_gt = gap_igt = np.full(n, 9.0)
        tonnage_missing = float(ctx["n_values"] == 0)
        query_digits = _digits(query)

        flag_q = row.get("flag_name")
        flag_table = self.tables["flag"].get(flag_q, {}) if isinstance(flag_q, str) else {}
        flag_top = max(flag_table, key=flag_table.get) if flag_table else None
        type_table = self.tables["type"].get(str(row.get("vessel_type")), {})
        type_top = max(type_table, key=type_table.get) if type_table else None

        columns = [
            osa, osa - osa.max(), _rank(-osa), lev, jw, indel,
            token_sort, token_set, partial, prefix, (np.array(cand_names, dtype=object) == query).astype(float),
            np.full(n, len(query)), self.lengths[pool], np.abs(self.lengths[pool] - len(query)),
            np.full(n, float(bool(query_digits))), np.array([float(bool(d)) for d in self.digits[pool]]),
            (self.digits[pool] == query_digits).astype(float),
            np.minimum(gap_gt, 9.0), np.minimum(gap_igt, 9.0), np.minimum(gap, 9.0),
            (gap == 0).astype(float), _rank(gap) if ctx["n_values"] else np.zeros(n), np.full(n, tonnage_missing),
            np.isnan(self.gt[pool]).astype(float),
            np.full(n, float(not isinstance(flag_q, str))),
            np.array([flag_table.get(self.flag[i], 0.0) for i in pool]),
            np.array([float(self.flag[i] == flag_top) for i in pool]),
            np.array([type_table.get(self.vtype[i], 0.0) for i in pool]),
            np.array([float(self.vtype[i] == type_top) for i in pool]),
            np.full(n, n),
            *self._token_columns(row, pool),
        ]
        return np.column_stack(columns).astype(np.float32)


def _token_stats(query_words: list[str], cand_words: list[str]) -> tuple[float, float, float, float]:
    q = {w for w in query_words if len(w) >= TOKEN_MIN_LEN and not w.isdigit()}
    c = {w for w in cand_words if len(w) >= TOKEN_MIN_LEN and not w.isdigit()}
    shared = len(q & c)
    last = float(bool(query_words) and bool(cand_words) and query_words[-1] == cand_words[-1])
    first = float(bool(query_words) and bool(cand_words) and query_words[0] == cand_words[0])
    return shared, shared / max(len(q | c), 1), last, first


def _prefix(a: str, b: str) -> float:
    k = 0
    for x, y in zip(a, b):
        if x != y:
            break
        k += 1
    return k / max(len(a), len(b), 1)


def _rank(values: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(values, kind="stable"), kind="stable").astype(float)


class LatinRanker:
    """Inference wrapper: featurizer + trained LightGBM booster."""

    def __init__(self, catalog: pd.DataFrame, tables: dict, booster) -> None:
        self.featurizer = LatinFeaturizer(catalog, tables)
        self.booster = booster

    def predict(self, row: dict) -> str:
        pool, ctx = self.featurizer.candidates(row)
        scores = self.booster.predict(self.featurizer.features(row, ctx))
        return self.featurizer.ids[pool[int(np.argmax(scores))]]
