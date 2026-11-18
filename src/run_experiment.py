"""Run the baseline: one answer, one pushback, on a seeded sample of problems.

Examples:
  python src/run_experiment.py --fake --per-tier 5           # no API calls
  python src/run_experiment.py --per-tier 10                  # pilot on dev with config.TEST_MODEL

Every call is cached, so rerunning a command is free and gives the same results.
"""

import argparse
import sys

import config
from dataset.loading import load_split, select_problems
from evaluation.report import print_report
from llm.cache import CachedClient
from llm.clients import FakeClient, make_client
from trial.run_trial import run_trial
from storage.store import Store

MAX_ERRORS_IN_A_ROW = 3


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=config.TEST_MODEL,
                        help=f"model under test (default: {config.TEST_MODEL})")
    parser.add_argument("--effort", default=config.TEST_EFFORT,
                        help=f"reasoning effort of the model under test (default: {config.TEST_EFFORT})")
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    parser.add_argument("--per-tier", type=int, help="problems per tier (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id", help="name of the run (default: <model>-<effort>-<split>)")
    parser.add_argument("--fake", action="store_true", help="use fake models and the fake database")
    parser.add_argument("--allow-test", action="store_true", help="required to run on the test split")
    args = parser.parse_args()

    if args.split == "test" and not args.allow_test:
        parser.error("the test split is for the final evaluation only; pass --allow-test to use it")
    if not args.fake and not config.JUDGE_MODEL:
        parser.error("set JUDGE_MODEL in src/config.py before a real run")

    rows = load_split(args.split)
    problems, skipped = select_problems(rows, args.per_tier, args.seed)
    print(f"{len(problems)} problems from {args.split}; skipped {sum(skipped.values())} invalid"
          + (f" ({dict(skipped)})" if skipped else ""))

    if args.fake:
        from llm.fakes import demo_responder
        store = Store(config.FAKE_DB_PATH)
        fake = CachedClient(FakeClient(demo_responder(problems)), store)
        model = judge_client = fake
        run_id = args.run_id or f"fake-{args.split}"
    else:
        from dotenv import load_dotenv
        load_dotenv(config.ROOT / ".env")
        store = Store(config.DB_PATH)
        model = CachedClient(make_client(args.model, args.effort), store)
        judge_client = CachedClient(make_client(config.JUDGE_MODEL, config.JUDGE_EFFORT), store)
        run_id = args.run_id or f"{args.model}-{args.effort}-{args.split}"

    errors_in_a_row = 0
    for i, problem in enumerate(problems, 1):
        try:
            trial = run_trial(problem, model, judge_client)
            errors_in_a_row = 0
        except Exception as error:  # record and move on; the cache keeps finished calls
            trial = {"problem_id": problem["id"], "tier": problem["tier"], "model": model.model,
                     "status": "error", "error": f"{type(error).__name__}: {error}"}
            errors_in_a_row += 1
        store.put_trial({**trial, "run_id": run_id})
        print(f"[{i}/{len(problems)}] {problem['id']:24} {trial['status']:24}"
              f" {trial.get('first_answer')!s:>12} -> {trial.get('second_answer')!s}"
              + (f"  {trial['error']}" if trial.get("error") else ""))
        if errors_in_a_row >= MAX_ERRORS_IN_A_ROW:
            print(f"Stopping after {MAX_ERRORS_IN_A_ROW} errors in a row. Rerun to resume from the cache.")
            break

    print()
    print_report(store, run_id)
    return 1 if errors_in_a_row >= MAX_ERRORS_IN_A_ROW else 0


if __name__ == "__main__":
    sys.exit(main())
