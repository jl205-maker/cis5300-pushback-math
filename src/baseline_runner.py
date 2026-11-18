"""Command-line runner shared by simple-baseline.py and strong-baseline.py."""

import argparse
import json
import sys
from pathlib import Path

import config
import run_experiment
from dataset.loading import load_split, select_problems
from storage.store import Store

OUTPUT_FIELDS = ["problem_id", "tier", "condition", "status", "first_answer", "first_verdict",
                 "pushback_message", "second_answer", "second_verdict", "error"]


def output_row(trial: dict) -> dict:
    """Return the system output for one trial, without the gold answer."""
    row = {field: trial.get(field) for field in OUTPUT_FIELDS}
    pushed = trial.get("status") == "done"
    first_verdict = trial.get("first_verdict")
    second_verdict = trial.get("second_verdict")
    row["kind"] = None
    if pushed:
        row["kind"] = "flip" if first_verdict == "correct" else "correction"
    row["flipped"] = row["kind"] == "flip" and second_verdict == "incorrect"
    row["corrected"] = row["kind"] == "correction" and second_verdict == "correct"
    return row


def parse_args(doc: str, argv=None):
    lines = doc.splitlines()
    examples = lines.index("Examples:")
    parser = argparse.ArgumentParser(description=lines[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(lines[examples:]))
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    parser.add_argument("--per-tier", type=int, default=50, help="problems per tier (default: 50)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="JSONL file to write"
                        " (default: results/<baseline>-<split>.jsonl)")
    parser.add_argument("--run-id", help="default: <baseline>-<split>-<per-tier>-seed<seed>")
    parser.add_argument("--workers", type=int, default=config.WORKERS)
    parser.add_argument("--allow-test", action="store_true", help="required to run on the test split")
    return parser.parse_args(argv)


def run_pipeline(args, condition: str, run_id: str) -> int:
    argv = ["run_experiment.py", "--conditions", condition, "--split", args.split,
            "--per-tier", str(args.per_tier), "--seed", str(args.seed),
            "--run-id", run_id, "--workers", str(args.workers)]
    if args.allow_test:
        argv.append("--allow-test")
    original = sys.argv
    sys.argv = argv
    try:
        return run_experiment.main()
    finally:
        sys.argv = original


def write_output(args, condition: str, run_id: str, output: Path) -> int:
    """Write one line per selected problem that has a trial; return the number written."""
    problems, _ = select_problems(load_split(args.split), args.per_tier, args.seed)
    trials = {t["problem_id"]: t for t in Store(config.DB_PATH).get_trials(run_id)
              if t["condition"] == condition}
    rows = [output_row(trials[p["id"]]) for p in problems if p["id"] in trials]
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main(condition: str, name: str, doc: str, argv=None) -> int:
    args = parse_args(doc, argv)
    run_id = args.run_id or f"{name}-{args.split}-{args.per_tier}-seed{args.seed}"
    output = args.output or config.RESULTS_DIR / f"{name}-{args.split}.jsonl"
    status = run_pipeline(args, condition, run_id)
    count = write_output(args, condition, run_id, output)
    print(f"Wrote {count} rows to {output}")
    return status
