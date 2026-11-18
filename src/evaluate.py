"""Report flip rates by pushback condition and difficulty, with 95% intervals and costs.

Examples:
  python src/evaluate.py --run-id gpt-5.5-low-train
  python src/evaluate.py --run-id gpt-5.5-low-train --by level --examples 5
  python src/evaluate.py --run-id run-a run-b --csv results/trials.csv
"""

import argparse

import config
from dataset.loading import load_metadata
from evaluation.metrics import GROUPINGS
from evaluation.report import export_csv, print_report
from storage.store import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[2:]))
    parser.add_argument("--run-id", nargs="+", required=True, help="one or more runs, reported in turn")
    parser.add_argument("--by", choices=GROUPINGS, default="tier",
                        help="group by tier, by source dataset, or by source with MATH split by level")
    parser.add_argument("--examples", type=int, default=0, metavar="N", help="list up to N flipped trials")
    parser.add_argument("--per-problem", action="store_true", help="list tokens and cost per problem")
    parser.add_argument("--csv", metavar="PATH", help="also write every trial with its metadata to a CSV file")
    args = parser.parse_args()

    store = Store(config.DB_PATH)
    metadata = load_metadata() if args.by != "tier" or args.csv else None
    print_report(store, args.run_id, args.by, metadata, args.per_problem, args.examples)
    if args.csv:
        rows = export_csv(store, args.run_id, args.csv, metadata)
        print(f"Wrote {rows} trials to {args.csv}")


if __name__ == "__main__":
    main()
