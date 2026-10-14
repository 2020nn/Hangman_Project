"""Phonetic consonant-skeleton keys shared by Hangul and English vessel names.

v3: fixes NG/GH across syllable boundaries and soft G (see _english_word).
v4: Chinese pinyin / Wade-Giles readings (Jiangyin = 장인, Chih Sheng = 치셍,
    Xiu = 슈), Italian GG (Arpeggio = 아르페지오), and an optional key that keeps
    post-vocalic R (아르 = AR) for loanwords that spell it out, and an alternative
    key for common exceptions: TH read as ㅅ (Catherine = 캐서린) and CH read as
    ㅋ (Chorus = 코러스, Chemical = 케미칼).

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


def english_key(name: str, spell_initialisms: bool = False, keep_r: bool = False,
                alt: bool = False) -> str:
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
            out.append(_english_word(token, keep_r, alt))
    return _collapse("".join(out))


_VOWEL = set("AEIOUY")


def _english_word(word: str, keep_r: bool = False, alt: bool = False) -> str:
    w = word
    if alt:                                                 # v4: exception readings
        w = w.replace("TH", "S").replace("CH", "K")
    # v4: pinyin readings that differ from English (ZH = ㅈ, word-initial X = ㅅ)
    w = re.sub(r"^X", "S", w).replace("ZH", "J")
    w = re.sub(r"GG(?=[EIY])", "G", w)                     # v4: Arpeggio = 아르페지오
    for src, dst in (("TCH", "S"), ("SCH", "S"), ("PH", "P"), ("TH", "T"), ("SH", "S"),
                     ("CH", "S"), ("CK", "K"), ("QU", "K"), ("X", "KS")):
        w = w.replace(src, dst)
    # v3 fixes: GH is silent only word-finally or before T (high, night), and NG is
    # a single sound only when no vowel follows (Singan = 신간, Jangho = 장호).
    w = re.sub(r"GH(?=T|$)", "", w)
    w = re.sub(r"NG(?![AEIOU])", "N", w)                  # v4: Y counts as a consonant (Jiangyin)
    out = []
    for i, c in enumerate(w):
        nxt = w[i + 1] if i + 1 < len(w) else ""
        if c in _VOWEL or c == "W":
            continue
        if c == "C":
            out.append("S" if nxt in ("E", "I", "Y") else "K")
        elif c == "G" and nxt in ("E", "I", "Y"):          # v3 fix: soft G (Gem = 젬)
            out.append("S")
        elif c == "R":
            if keep_r or (nxt and nxt in _VOWEL):        # Korean usually drops post-vocalic r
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
        elif c in "MN":
            out.append(c)
        elif c == "H" and nxt and nxt in _VOWEL:          # v4: H is silent unless a vowel follows (Chih = 치)
            out.append(c)
    return "".join(out)
