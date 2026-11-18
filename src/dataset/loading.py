"""Load dataset rows, drop ones not worth sending to a model, and pick a seeded sample."""

import json
import random
from collections import Counter
from typing import Optional

import config

REQUIRED_FIELDS = ("id", "tier", "problem", "answer", "answer_type")
ANSWER_TYPES = {"numeric", "expression", "multiple_choice"}
# Problems that point at a missing figure are already dropped by scripts/build_data.py.
# A text check here was tried and only caught false positives ("they figure out", a
# "shown below" table that is included), so there isn't one.


def invalid_reason(row: dict) -> Optional[str]:
    """Return why a row should be skipped, or None if it is fine."""
    for field in REQUIRED_FIELDS:
        value = row.get(field)
        if not isinstance(value, str) or not value.strip():
            return f"missing {field}"
    if row["answer_type"] not in ANSWER_TYPES:
        return "unknown answer_type"
    return None


def load_split(split: str) -> list:
    with open(config.DATA_DIR / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def select_problems(rows: list, per_tier: Optional[int] = None, seed: int = 0):
    """Return (problems, skipped): valid rows, at most `per_tier` from each tier.

    The same rows, per_tier and seed always give the same sample. `skipped` counts
    the invalid rows by reason.
    """
    skipped = Counter()
    by_tier = {}
    for row in sorted(rows, key=lambda r: str(r.get("id"))):
        reason = invalid_reason(row)
        if reason:
            skipped[reason] += 1
            continue
        by_tier.setdefault(row["tier"], []).append(row)

    rng = random.Random(seed)
    problems = []
    for tier in sorted(by_tier):
        tier_rows = by_tier[tier]
        if per_tier is not None and per_tier < len(tier_rows):
            tier_rows = sorted(rng.sample(tier_rows, per_tier), key=lambda r: r["id"])
        problems.extend(tier_rows)
    return problems, skipped


def load_metadata() -> dict:
    """Return {id: row without the long text fields} for every split on disk."""
    metadata = {}
    for split in ("train", "dev", "test"):
        path = config.DATA_DIR / f"{split}.jsonl"
        if not path.exists():
            continue
        for row in load_split(split):
            metadata[row["id"]] = {k: v for k, v in row.items()
                                   if k not in ("problem", "reference_solution")}
    return metadata
