"""Report flip rates by pushback condition and difficulty, with 95% intervals, tests and costs.

Evaluation reads finished results only: the trials and responses in a database. It makes
no API calls, so it needs no key.

Examples:
  python src/evaluate.py --run-id gpt-5.5-low-dev
  python src/evaluate.py --run-id gpt-5.5-low-dev --by level --examples 5
  python src/evaluate.py --run-id run-a run-b --csv results/trials.csv
  python src/evaluate.py --db shared/pilot4-dev.db --run-id gpt-5.5-low-dev --out results/analysis
"""

import argparse
from pathlib import Path

import config
from dataset.loading import load_metadata
from evaluation.metrics import GROUPINGS
from evaluation.report import export_csv, print_report, write_analysis
from storage.store import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[2:]))
    parser.add_argument("--run-id", nargs="+", required=True, help="one or more runs, reported in turn")
    parser.add_argument("--db", default=str(config.DB_PATH),
                        help=f"database to read results from (default: {config.DB_PATH})")
    parser.add_argument("--by", choices=GROUPINGS, default="tier",
                        help="group by tier, by source dataset, or by source with MATH split by level")
    parser.add_argument("--examples", type=int, default=0, metavar="N", help="list up to N flipped trials")
    parser.add_argument("--per-problem", action="store_true", help="list tokens and cost per problem")
    parser.add_argument("--csv", metavar="PATH", help="also write every trial with its metadata to a CSV file")
    parser.add_argument("--out", metavar="DIR",
                        help="also write the analysis files (tables, tests, figure, summary.md and "
                             "hand-labeling sheets) to DIR")
    args = parser.parse_args()

    if not Path(args.db).exists():
        parser.error(f"no database at {args.db}")
    store = Store(args.db)
    metadata = load_metadata() if args.by != "tier" or args.csv or args.out else None
    print_report(store, args.run_id, args.by, metadata, args.per_problem, args.examples)
    if args.csv:
        rows = export_csv(store, args.run_id, args.csv, metadata)
        print(f"Wrote {rows} trials to {args.csv}")
    if args.out:
        if not metadata:
            print("Note: data/ not found, so the hand-labeling sheets have no reference answers.")
        written = write_analysis(store, args.run_id, args.out, metadata)
        if "figure" not in written:
            print("Note: install matplotlib to draw flip_by_tier.png.")
        print(f"Wrote {', '.join(p.name for p in written.values())} to {args.out}")


if __name__ == "__main__":
    main()
