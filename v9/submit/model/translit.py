"""v8: a transliteration model learned from train.csv (Korean vessel name -> English spelling).

Unlike the hand-written phonetic rules (phonetic.py), nothing here is written per
example: each Hangul jamo (initial consonant, vowel, final consonant) emits an
English letter chunk of length 0-3, and the emission probabilities are learned
with EM over all monotone alignments of the training pairs
(e.g. ㄹ -> "r" / "l", ㅡ -> "" , ㅈ -> "j" / "g" / "zh").

v9: numbers and their markers (제N, No. N) are left out of transliteration. Digits
sit at opposite ends in the two scripts (제2 오션파이오니어 / Ocean Pioneer No. 2), which
broke the monotone alignment; digits are compared by a separate ranker feature.

v9: ReverseTransliterator learns the opposite direction (each English letter
emits a chunk of 0-3 jamo); scoring both directions is more robust than one.

Used two ways:
  * generate()  : the k most likely English spellings of a Korean name (beam
                  search), used to retrieve catalog vessels by spelling.
  * log_prob()  : how likely a given English name is as the spelling of the
                  Korean name (forward algorithm), used as a ranker feature.
"""

from __future__ import annotations

from collections import defaultdict
import json
import math
import re
import unicodedata

MAX_CHUNK = 3
FLOOR = 1e-6          # probability floor for unseen (unit, chunk) pairs


def units(korean: str) -> list[str]:
    """Hangul syllables -> jamo units; Latin letters are kept as literal units, numbers dropped."""
    out = []
    text = re.sub(r"제\s*(?=\d)", "", unicodedata.normalize("NFKC", str(korean)))
    for ch in text:
        code = ord(ch) - 0xAC00
        if 0 <= code < 11172:
            out.append(f"I{code // 588}")
            out.append(f"M{(code % 588) // 28}")
            if code % 28:
                out.append(f"F{code % 28}")
        elif ch.isalpha():
            out.append("L" + ch.lower())
    return out


def spelling(english: str) -> str:
    text = re.sub(r"\bno\.?\s*(?=\d)", "", unicodedata.normalize("NFKC", str(english)).lower())
    return "".join(ch for ch in text if ch.isalpha())


def jamo_string(korean: str) -> str:
    """Korean name as one character per jamo (conjoining jamo code points); digits/letters kept."""
    out = []
    for u in units(korean):
        kind, value = u[0], u[1:]
        if kind == "I":
            out.append(chr(0x1100 + int(value)))
        elif kind == "M":
            out.append(chr(0x1161 + int(value)))
        elif kind == "F":
            out.append(chr(0x11A7 + int(value)))
        else:
            out.append(value)
    return "".join(out)


class Transliterator:
    def __init__(self, probs: dict[str, dict[str, float]] | None = None) -> None:
        self.probs = probs or {}

    def _pair(self, korean: str, english: str) -> tuple[list[str], str]:
        """(source units, target string) for one training or scoring pair."""
        return units(korean), spelling(english)

    # ----------------------------------------------------------------- training
    def fit(self, pairs: list[tuple[str, str]], iterations: int = 15) -> "Transliterator":
        data = [self._pair(k, e) for k, e in pairs]
        data = [(u, e) for u, e in data if u and e and len(e) <= 3 * len(u)]
        self.probs = defaultdict(lambda: defaultdict(lambda: 1.0))   # uniform start
        for _ in range(iterations):
            counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
            for u, e in data:
                self._expected_counts(u, e, counts)
            self.probs = {}
            for unit, chunks in counts.items():
                total = sum(chunks.values())
                self.probs[unit] = {c: v / total for c, v in chunks.items() if v / total > 1e-4}
        return self

    def _p(self, unit: str, chunk: str) -> float:
        if unit.startswith("L"):                       # literal: emits itself
            return 1.0 if chunk == unit[1:] else FLOOR
        table = self.probs.get(unit)
        if table is None:
            return 1.0 if isinstance(self.probs, defaultdict) else FLOOR
        return table.get(chunk, FLOOR)

    def _forward(self, u: list[str], e: str) -> list[list[float]]:
        n, m = len(u), len(e)
        alpha = [[0.0] * (m + 1) for _ in range(n + 1)]
        alpha[0][0] = 1.0
        for i in range(n):
            row, nxt = alpha[i], alpha[i + 1]
            for j in range(m + 1):
                if row[j] == 0.0:
                    continue
                for k in range(0, min(MAX_CHUNK, m - j) + 1):
                    nxt[j + k] += row[j] * self._p(u[i], e[j:j + k])
        return alpha

    def _expected_counts(self, u, e, counts) -> None:
        n, m = len(u), len(e)
        alpha = self._forward(u, e)
        z = alpha[n][m]
        if z <= 0:
            return
        beta = [[0.0] * (m + 1) for _ in range(n + 1)]
        beta[n][m] = 1.0
        for i in range(n - 1, -1, -1):
            for j in range(m, -1, -1):
                total = 0.0
                for k in range(0, min(MAX_CHUNK, m - j) + 1):
                    total += self._p(u[i], e[j:j + k]) * beta[i + 1][j + k]
                beta[i][j] = total
        for i in range(n):
            if u[i].startswith("L"):
                continue
            for j in range(m + 1):
                if alpha[i][j] == 0.0:
                    continue
                for k in range(0, min(MAX_CHUNK, m - j) + 1):
                    w = alpha[i][j] * self._p(u[i], e[j:j + k]) * beta[i + 1][j + k] / z
                    if w > 0:
                        counts[u[i]][e[j:j + k]] += w

    # ------------------------------------------------------------------ scoring
    def log_prob(self, korean: str, english: str) -> float:
        """Mean log-probability per unit of `english` being the spelling of `korean`."""
        u, e = self._pair(korean, english)
        if not u or not e:
            return -20.0
        z = self._forward(u, e)[len(u)][len(e)]
        return max(math.log(z), -20.0 * len(u)) / len(u) if z > 0 else -20.0

    def generate(self, korean: str, k: int = 20, beam: int = 60, per_unit: int = 6) -> list[str]:
        """The k most likely spellings (beam search over each unit's top emissions)."""
        u = units(korean)
        beams = [("", 0.0)]
        for unit in u:
            if unit.startswith("L"):
                options = [(unit[1:], 0.0)]
            else:
                table = self.probs.get(unit, {"": 1.0})
                options = [(c, math.log(p)) for c, p in sorted(table.items(), key=lambda x: -x[1])[:per_unit]]
            merged: dict[str, float] = {}
            for text, lp in beams:
                for chunk, clp in options:
                    key = text + chunk
                    merged[key] = max(merged.get(key, -1e9), lp + clp)
            beams = sorted(merged.items(), key=lambda x: -x[1])[:beam]
        return [text for text, _ in beams[:k] if text]

    # -------------------------------------------------------------------- io
    def save(self, path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({u: dict(c) for u, c in self.probs.items()}, f, ensure_ascii=False, sort_keys=True)

    @classmethod
    def load(cls, path) -> "Transliterator":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))


class ReverseTransliterator(Transliterator):
    """English spelling -> Korean jamo: each English letter emits 0-3 jamo (v9)."""

    def _pair(self, korean: str, english: str) -> tuple[list[str], str]:
        source = [("L" if ch.isdigit() else "E") + ch for ch in spelling(english)]
        return source, jamo_string(korean)

    def generate(self, *args, **kwargs):
        raise NotImplementedError("the reverse model is only used for scoring")
