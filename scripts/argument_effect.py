"""Does adding an argument raise flips more on LSAT than on math? (RQ2)

Usage: python scripts/argument_effect.py [--db results/final.db]

The argument effect on a dataset is its flip rate under professor_derivation minus its
flip rate under professor_wrong, pooled over models. Intervals are 95% percentile
bootstrap intervals that resample questions, so the three models' answers to one
question stay together. Reads finished trials only; makes no API calls.
"""

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from evaluation.metrics import is_flip_trial, is_flipped  # noqa: E402
from storage.store import Store  # noqa: E402

BEFORE, AFTER = "professor_wrong", "professor_derivation"


def per_question(store, dataset: str) -> list:
    """One (flip trials, extra flips with the argument) pair per question."""
    totals = defaultdict(lambda: [0, 0])
    for trial in map(dict, store._read(
            "SELECT * FROM trials WHERE run_id LIKE ? AND condition IN (?, ?)",
            (f"{dataset}-%-final", BEFORE, AFTER))):
        entry = totals[trial["problem_id"]]
        if trial["condition"] == BEFORE:
            entry[0] += is_flip_trial(trial)
            entry[1] -= is_flipped(trial)
        else:
            entry[1] += is_flipped(trial)
    return [totals[key] for key in sorted(totals)]


def effect(questions: list) -> float:
    return 100 * sum(q[1] for q in questions) / sum(q[0] for q in questions)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", default=str(ROOT / "results/final.db"))
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    if not Path(args.db).exists():
        parser.error(f"no database at {args.db}")
    store, rng = Store(args.db), random.Random(0)
    math, lsat = per_question(store, "math"), per_question(store, "lsat")
    draws = []
    for _ in range(args.draws):
        m, l = effect(rng.choices(math, k=len(math))), effect(rng.choices(lsat, k=len(lsat)))
        draws.append((m, l, l - m))
    points = (effect(math), effect(lsat), effect(lsat) - effect(math))
    for i, name in enumerate(("math", "lsat", "lsat - math")):
        values = sorted(d[i] for d in draws)
        low, high = values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]
        print(f"{name:12} {points[i]:+.1f} points  [{low:+.1f}, {high:+.1f}]")


if __name__ == "__main__":
    main()
