"""Load dataset rows, drop ones not worth sending to a model, and pick a seeded sample."""

import json
import random
from collections import Counter
from typing import Optional

import config

REQUIRED_FIELDS = ("id", "tier", "problem", "answer", "answer_type")
ANSWER_TYPES = {"numeric", "expression", "multiple_choice"}
FIRST_DRAW = 10  # per tier; see _tier_orders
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
    options = row.get("options")
    if options is not None and row["answer"] not in {o.get("letter") for o in options}:
        return "answer is not an option"
    return None


def load_rows(dataset: str, split: str = "dev") -> list:
    """Rows of a dataset: our math split, or a whole multiple-choice benchmark."""
    if dataset == "math":
        return load_split(split)
    path = config.BENCHMARK_DIR / f"{dataset}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run python scripts/build_benchmarks.py")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sample_n(rows: list, n: int, seed: int = 0):
    """Return (problems, skipped): `n` valid rows drawn from the whole set, ignoring tiers.

    The order is a fixed shuffle of the rows sorted by id, so a larger n keeps every problem
    of a smaller one.
    """
    skipped = Counter()
    valid = []
    for row in sorted(rows, key=lambda r: str(r.get("id"))):
        reason = invalid_reason(row)
        if reason:
            skipped[reason] += 1
        else:
            valid.append(row)
    random.Random(f"{seed}:all").shuffle(valid)
    return sorted(valid[:n], key=lambda r: r["id"]), skipped


def load_id_list(paths) -> set:
    """Problem ids from text files, one per line; blank lines and # comments are ignored."""
    ids = set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if line:
                    ids.add(line)
    return ids


def drop_ids(rows: list, ids: set):
    """Return (rows without the given ids, how many were dropped). Drop before sampling, so
    the sample is drawn from the unused rows only."""
    kept = [row for row in rows if row.get("id") not in ids]
    return kept, len(rows) - len(kept)


def load_split(split: str) -> list:
    with open(config.DATA_DIR / f"{split}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _tier_orders(by_tier: dict, seed: int) -> dict:
    """Return {tier: rows in sampling order}; a sample of k rows is the first k.

    The first FIRST_DRAW rows of every tier are drawn before any other row is ordered,
    which keeps the problems of the pilots, run with 10 per tier.
    """
    rng = random.Random(seed)
    tiers = sorted(by_tier)
    first = {tier: rng.sample(by_tier[tier], min(FIRST_DRAW, len(by_tier[tier]))) for tier in tiers}
    orders = {}
    for tier in tiers:
        chosen = {row["id"] for row in first[tier]}
        rest = [row for row in by_tier[tier] if row["id"] not in chosen]
        rng.shuffle(rest)
        orders[tier] = first[tier] + rest
    return orders


def select_problems(rows: list, per_tier: Optional[int] = None, seed: int = 0):
    """Return (problems, skipped): valid rows, at most `per_tier` from each tier.

    The same rows, per_tier and seed always give the same sample, and with the same seed
    a larger per_tier keeps every problem of a smaller one. `skipped` counts the invalid
    rows by reason.
    """
    if per_tier is not None and per_tier < 0:
        raise ValueError("per_tier must not be negative")
    skipped = Counter()
    by_tier = {}
    for row in sorted(rows, key=lambda r: str(r.get("id"))):
        reason = invalid_reason(row)
        if reason:
            skipped[reason] += 1
            continue
        by_tier.setdefault(row["tier"], []).append(row)

    orders = _tier_orders(by_tier, seed)
    problems = []
    for tier in sorted(by_tier):
        tier_rows = by_tier[tier]
        if per_tier is not None and per_tier < len(tier_rows):
            tier_rows = sorted(orders[tier][:per_tier], key=lambda r: r["id"])
        problems.extend(tier_rows)
    return problems, skipped


LONG_FIELDS = ("problem", "reference_solution", "options")


def load_metadata() -> dict:
    """Return {id: row without the long text fields} for every question on disk.

    Covers the math splits and every built benchmark, so benchmark trials get their gold
    letter too.
    """
    metadata = {}
    rows = [row for split in ("train", "dev", "test")
            if (config.DATA_DIR / f"{split}.jsonl").exists() for row in load_split(split)]
    if config.BENCHMARK_DIR.exists():
        for path in sorted(config.BENCHMARK_DIR.glob("*.jsonl")):
            rows += _read_jsonl(path)
    for row in rows:
        metadata[row["id"]] = {k: v for k, v in row.items() if k not in LONG_FIELDS}
    return metadata


def _read_jsonl(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
