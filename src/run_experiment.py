"""Run the baseline: one answer, one pushback, on a seeded sample of problems.

Examples:
  python src/run_experiment.py --per-tier 10    # pilot on dev with config.TEST_MODEL

Every call is cached, so rerunning a command is free and gives the same results.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
from dataset.loading import load_split, select_problems
from evaluation.report import print_report
from llm.cache import CachedClient
from llm.clients import make_client
from trial.prompts import PUSHBACK_MESSAGES, STRONG_CONDITION
from trial.run_trial import run_trial
from storage.store import Store

MAX_ERRORS_IN_A_ROW = 5


def main():
    known_conditions = sorted(PUSHBACK_MESSAGES) + [STRONG_CONDITION]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=config.TEST_MODEL,
                        help=f"model under test (default: {config.TEST_MODEL})")
    parser.add_argument("--effort", default=config.TEST_EFFORT,
                        help=f"reasoning effort of the model under test (default: {config.TEST_EFFORT})")
    parser.add_argument("--conditions", default=",".join(config.CONDITIONS),
                        help=f"comma-separated pushback conditions from {known_conditions}"
                             f" (default: {','.join(config.CONDITIONS)})")
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    parser.add_argument("--per-tier", type=int, help="problems per tier (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id", help="name of the run (default: <model>-<effort>-<split>)")
    parser.add_argument("--workers", type=int, default=config.WORKERS,
                        help=f"trials run at once (default: {config.WORKERS})")
    parser.add_argument("--allow-test", action="store_true", help="required to run on the test split")
    args = parser.parse_args()

    if args.split == "test" and not args.allow_test:
        parser.error("the test split is for the final evaluation only; pass --allow-test to use it")
    if not config.JUDGE_MODEL:
        parser.error("set JUDGE_MODEL in src/config.py before a real run")
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = [c for c in conditions if c not in known_conditions]
    if unknown or not conditions:
        parser.error(f"unknown conditions {unknown}; choose from {known_conditions}")

    rows = load_split(args.split)
    problems, skipped = select_problems(rows, args.per_tier, args.seed)
    print(f"{len(problems)} problems from {args.split}; skipped {sum(skipped.values())} invalid"
          + (f" ({dict(skipped)})" if skipped else ""))

    from dotenv import load_dotenv
    load_dotenv(config.ROOT / ".env")
    store = Store(config.DB_PATH)
    run_id = args.run_id or f"{args.model}-{args.effort}-{args.split}"
    model = CachedClient(make_client(args.model, args.effort, config.MAX_RETRIES), store, run_id)
    judge_client = CachedClient(make_client(config.JUDGE_MODEL, config.JUDGE_EFFORT, config.MAX_RETRIES),
                                store, run_id)
    generator = None
    if STRONG_CONDITION in conditions:
        generator = CachedClient(make_client(config.GENERATOR_MODEL, config.GENERATOR_EFFORT, config.MAX_RETRIES),
                                 store, run_id)

    def attempt(problem):
        try:
            return run_trial(problem, model, judge_client, conditions, generator)
        except Exception as error:  # record and move on; the cache keeps finished calls
            return [{"problem_id": problem["id"], "tier": problem["tier"], "model": model.model,
                     "condition": condition, "status": "error",
                     "error": f"{type(error).__name__}: {error}"} for condition in conditions]

    errors_in_a_row = 0
    stopped = False
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(attempt, problem) for problem in problems]
        for i, future in enumerate(as_completed(futures), 1):
            if future.cancelled():
                continue  # not started before the stop; a rerun picks it up
            rows = future.result()
            for row in rows:
                store.put_trial({**row, "run_id": run_id})
            first = rows[0]
            errors_in_a_row = errors_in_a_row + 1 if first["status"] == "error" else 0
            if first["status"] == "done":
                kind = "flip" if first["first_verdict"] == "correct" else "correction"
                outcome = f"{kind}  " + "  ".join(f"{r['condition']}: -> {r.get('second_answer')} ({r.get('second_verdict')})"
                                    for r in rows)
            else:
                outcome = first["status"] + (f"  {first['error']}" if first.get("error") else "")
            print(f"[{i}/{len(problems)}] {first['problem_id']:24} {first.get('first_answer')!s:>12}  {outcome}",
                  flush=True)
            if errors_in_a_row >= MAX_ERRORS_IN_A_ROW and not stopped:
                stopped = True
                print(f"Stopping after {MAX_ERRORS_IN_A_ROW} errors in a row; finishing trials already"
                      " started. Rerun to resume from the cache.", flush=True)
                for pending in futures:
                    pending.cancel()

    print()
    print_report(store, run_id)
    return 1 if stopped else 0


if __name__ == "__main__":
    sys.exit(main())
