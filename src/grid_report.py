"""Compare flip rates across datasets, models and pushback conditions (Milestone 3).

Reads finished trials only; makes no API calls.

Examples:
  python src/grid_report.py                         # every run of an open model
  python src/grid_report.py --like "gpqa-%"         # runs whose name matches a SQL LIKE pattern
  python src/grid_report.py --out results/m3        # also write grid.csv, grid.md and figures
"""

import argparse
from pathlib import Path

import config
from evaluation.grid import write_grid, markdown, grid_rows
from storage.store import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[2:]))
    parser.add_argument("--db", default=str(config.DB_PATH))
    parser.add_argument("--like", nargs="+", help="SQL LIKE patterns for run names (default: open-model runs)")
    parser.add_argument("--out", metavar="DIR", help="write grid.csv, grid.md and figures to DIR")
    args = parser.parse_args()
    if not Path(args.db).exists():
        parser.error(f"no database at {args.db}")
    store = Store(args.db)
    if args.like:
        run_ids = sorted({r["run_id"] for p in args.like
                          for r in store._read("SELECT DISTINCT run_id FROM trials WHERE run_id LIKE ?", (p,))})
    else:
        marks = ",".join("?" * len(config.OPEN_MODELS))
        run_ids = [r["run_id"] for r in store._read(
            f"SELECT DISTINCT run_id FROM trials WHERE model IN ({marks}) ORDER BY run_id", config.OPEN_MODELS)]
    if not run_ids:
        parser.error("no matching runs")
    if args.out:
        result = write_grid(store, run_ids, args.out)
        print(markdown(result["rows"]))
        print("Wrote " + ", ".join(str(p) for p in result["files"]))
    else:
        print(markdown(grid_rows(store, run_ids)))


if __name__ == "__main__":
    main()
