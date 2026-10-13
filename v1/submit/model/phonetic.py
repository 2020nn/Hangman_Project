"""Phonetic consonant-skeleton keys shared by Hangul and English vessel names.

Both scripts are reduced to the same coarse consonant classes so that, e.g.,
스타크리퍼 and "Star Clipper" map to similar strings. Rule based only; no
external data.
"""

from __future__ import annotations

import re
import unicodedata

# Hangul jamo -> consonant class ("" = dropped)
_INITIAL = ["K", "K", "N", "T", "T", "L", "M", "P", "P", "S", "S", "", "S", "S", "S", "K", "T", "P", "H"]
_FINAL = ["", "K", "K", "K", "N", "N", "N", "T", "L", "LK", "LM", "LP", "LS", "LT", "LP", "LH",
          "M", "P", "PS", "S", "S", "N", "S", "S", "K", "T", "P", "H"]

# Spoken English letter names, used for initialisms written in Hangul (TY -> 티와이)
_LETTER = {
    "A": "", "B": "P", "C": "S", "D": "T", "E": "", "F": "P", "G": "S", "H": "S", "I": "",
    "J": "S", "K": "K", "L": "L", "M": "M", "N": "N", "O": "", "P": "P", "Q": "K", "R": "L",
    "S": "S", "T": "T", "U": "", "V": "P", "W": "TPL", "X": "KS", "Y": "", "Z": "ST",
}


def _collapse(key: str) -> str:
    return re.sub(r"(.)\1+", r"\1", key)


def hangul_key(name: str) -> str:
    name = unicodedata.normalize("NFKC", str(name)).upper()
    name = re.sub(r"제\s*(\d+)", r"\1", name)          # 제7하나 -> 7하나
    name = re.sub(r"호$", "", name.strip())             # trailing ship suffix
    out = []
    for ch in name:
        code = ord(ch) - 0xAC00
        if 0 <= code < 11172:
            out.append(_INITIAL[code // 588] + _FINAL[code % 28])
        elif ch.isdigit():
            out.append(ch)
        elif ch.isalpha():
            out.append(english_key(ch))
    return _collapse("".join(out))


def english_key(name: str, spell_initialisms: bool = False) -> str:
    name = unicodedata.normalize("NFKC", str(name)).upper()
    name = re.sub(r"\bNO\.?\s*(\d+)", r"\1", name)     # No. 7 -> 7
    tokens = re.findall(r"[A-Z]+|\d+", name)
    out = []
    for token in tokens:
        if token.isdigit():
            out.append(token)
        elif spell_initialisms and len(token) <= 3 and not re.search(r"[AEIOU]", token[1:] or "X"):
            out.append("".join(_LETTER[c] for c in token))
        else:
            out.append(_english_word(token))
    return _collapse("".join(out))


_VOWEL = set("AEIOUY")


def _english_word(word: str) -> str:
    w = word
    for src, dst in (("TCH", "S"), ("SCH", "S"), ("PH", "P"), ("TH", "T"), ("SH", "S"),
                     ("CH", "S"), ("CK", "K"), ("GH", ""), ("QU", "K"), ("X", "KS"), ("NG", "N")):
        w = w.replace(src, dst)
    out = []
    for i, c in enumerate(w):
        nxt = w[i + 1] if i + 1 < len(w) else ""
        if c in _VOWEL or c == "W":
            continue
        if c == "C":
            out.append("S" if nxt in ("E", "I", "Y") else "K")
        elif c == "R":
            if nxt and nxt in _VOWEL:                    # Korean drops post-vocalic r
                out.append("L")
        elif c in "GK":
            out.append("K")
        elif c in "DT":
            out.append("T")
        elif c in "BPFV":
            out.append("P")
        elif c in "SZJ":
            out.append("S")
        elif c == "L":
            out.append("L")
        elif c in "MNH":
            out.append(c)
    return "".join(out)
