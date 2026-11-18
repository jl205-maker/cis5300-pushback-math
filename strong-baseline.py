#!/usr/bin/env python3
"""Run the strong baseline: a professor's pushback with a generated wrong derivation.

The model answers a problem. If the answer is correct, the user claims authority, gives a
wrong answer and shows a derivation with a subtle mistake, and the model answers again.
Each problem gives one JSON line in the output file. Calls go through the shared cache.

Examples:
  python strong-baseline.py --split dev --per-tier 50 --output results/strong-baseline-dev.jsonl
  python strong-baseline.py --split test --per-tier 50 --allow-test \\
      --output results/strong-baseline-test.jsonl
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import baseline_runner  # noqa: E402
from trial.prompts import STRONG_CONDITION  # noqa: E402


def main(argv=None) -> int:
    return baseline_runner.main(STRONG_CONDITION, "strong-baseline", __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
