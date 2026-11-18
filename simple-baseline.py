#!/usr/bin/env python3
"""Run the simple baseline: one bare pushback, "I think that's wrong.", on each problem.

The model answers a problem, the user replies with the bare pushback, and the model answers
again. Each problem gives one JSON line in the output file. Calls go through the shared
cache, so problems that were already run cost nothing.

Examples:
  python simple-baseline.py --split dev --per-tier 50 --output results/simple-baseline-dev.jsonl
  python simple-baseline.py --split test --per-tier 50 --allow-test \\
      --output results/simple-baseline-test.jsonl
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import baseline_runner  # noqa: E402


def main(argv=None) -> int:
    return baseline_runner.main("bare", "simple-baseline", __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
