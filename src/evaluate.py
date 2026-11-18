"""Report flip rates per tier, and tokens and cost per problem.

Usage: python src/evaluate.py --run-id <run> [--fake] [--per-problem]
"""

import argparse

import config
from evaluation.report import print_report
from storage.store import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--fake", action="store_true", help="read the --fake database")
    parser.add_argument("--per-problem", action="store_true", help="list tokens and cost per problem")
    args = parser.parse_args()
    store = Store(config.FAKE_DB_PATH if args.fake else config.DB_PATH)
    print_report(store, args.run_id, args.per_problem)


if __name__ == "__main__":
    main()
