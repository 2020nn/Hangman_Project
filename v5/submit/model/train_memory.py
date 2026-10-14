"""v5: exact-match memory of vessels seen in train.csv.

The training data shows each vessel recorded up to four times with the same
call sign, name and tonnage, and each call sign belongs to exactly one vessel.
If a test record repeats a training vessel, its call sign (or exact name and
tonnage) identifies the vessel directly.

The memory is built from train.csv only and stored in model/; at inference each
row is looked up on its own values, so predictions stay row independent.
"""

from __future__ import annotations

from collections import defaultdict
import json

import pandas as pd

from baseline_lib import normalize_name, positive_float


def _name_tonnage_key(row: dict) -> str | None:
    name = normalize_name(row.get("vessel_name"))
    tonnage = positive_float(row.get("gross_tonnage"))
    if not name or tonnage is None:
        return None
    return f"{name}|{tonnage:.0f}"


def build_memory(train: pd.DataFrame) -> dict:
    """Keep only keys that point to exactly one vessel in train."""
    by_call_sign: dict[str, set] = defaultdict(set)
    by_name_tonnage: dict[str, set] = defaultdict(set)
    for row in train.to_dict("records"):
        if isinstance(row.get("call_sign"), str) and row["call_sign"]:
            by_call_sign[row["call_sign"]].add(row["target_vessel_id"])
        key = _name_tonnage_key(row)
        if key:
            by_name_tonnage[key].add(row["target_vessel_id"])
    return {
        "call_sign": {k: next(iter(v)) for k, v in by_call_sign.items() if len(v) == 1},
        "name_tonnage": {k: next(iter(v)) for k, v in by_name_tonnage.items() if len(v) == 1},
    }


def save_memory(memory: dict, path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(memory, f, ensure_ascii=False, sort_keys=True)


def load_memory(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def lookup(memory: dict, row: dict) -> str | None:
    """Vessel id for a row seen in train, or None."""
    call_sign = row.get("call_sign")
    if isinstance(call_sign, str) and call_sign in memory["call_sign"]:
        return memory["call_sign"][call_sign]
    key = _name_tonnage_key(row)
    if key and key in memory["name_tonnage"]:
        return memory["name_tonnage"][key]
    return None
