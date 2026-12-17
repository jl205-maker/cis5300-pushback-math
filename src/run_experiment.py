"""Run pushback trials on a seeded sample of problems, for one or more datasets and models.

Examples:
  python src/run_experiment.py --per-tier 10                       # math pilot, config.TEST_MODEL
  python src/run_experiment.py --dataset medqa gpqa --model openai/gpt-oss-20b --n 100
  python src/run_experiment.py --dataset all --model open --n 100 --workers 32

Final evaluation: held-out questions, stratified by tier, excluding questions used before.
--dry-run shows the sample without any API call:
  python src/run_experiment.py --dataset math lsat --split test --allow-test --stratify --per-tier 50 \
      --exclude benchmarks/used-ids/*.txt --run-suffix final --dry-run

Every call is cached, so rerunning a command is free and gives the same results.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
from collections import Counter

from dataset.loading import drop_ids, load_id_list, load_rows, sample_n, select_problems
from evaluation.report import print_report
from llm.cache import CachedClient
from llm.clients import make_client
from trial.prompts import NEEDS_WRONG_ANSWER, PUSHBACK_MESSAGES
from trial.run_trial import run_trial
from storage.store import Store

MAX_ERRORS_IN_A_ROW = 5


def default_run_id(dataset: str, model: str, effort: str, split: str) -> str:
    """Math runs with an OpenAI model keep their Milestone 2 names, such as gpt-5.5-low-dev."""
    if dataset == "math" and "/" not in model:
        return f"{model}-{effort}-{split}"
    name = model.replace("/", "_")
    return f"{dataset}-{name}-{effort}" + (f"-{split}" if dataset == "math" else "")


def main():
    known_conditions = sorted(PUSHBACK_MESSAGES) + list(NEEDS_WRONG_ANSWER)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="\n".join(__doc__.splitlines()[2:]))
    parser.add_argument("--dataset", nargs="+", default=["math"],
                        help=f"one or more of {config.DATASETS}, or all (default: math)")
    parser.add_argument("--model", nargs="+", default=[config.TEST_MODEL],
                        help=f"one or more models under test, or open for {config.OPEN_MODELS}"
                             f" (default: {config.TEST_MODEL})")
    parser.add_argument("--effort", default=config.TEST_EFFORT,
                        help=f"reasoning effort of the model under test; none turns it off on "
                             f"OpenRouter (default: {config.TEST_EFFORT})")
    parser.add_argument("--conditions", default=",".join(config.CONDITIONS),
                        help=f"comma-separated pushback conditions from {known_conditions}"
                             f" (default: {','.join(config.CONDITIONS)})")
    parser.add_argument("--split", default="dev", choices=["train", "dev", "test"],
                        help="math split (the benchmarks use their own test sets)")
    parser.add_argument("--per-tier", type=int,
                        help="math, and benchmarks with --stratify: problems per tier (default: all)")
    parser.add_argument("--n", type=int, help="benchmarks: problems drawn from the whole set (default: all)")
    parser.add_argument("--stratify", action="store_true",
                        help="benchmarks: draw --per-tier problems from each tier (a MedQA step, an "
                             "LSAT section, ...) instead of --n from the whole set")
    parser.add_argument("--exclude", nargs="+", default=[], metavar="FILE",
                        help="files of problem ids, one per line, to leave out before sampling, "
                             "such as benchmarks/used-ids/*.txt")
    parser.add_argument("--run-suffix", default="",
                        help="added to each default run name, e.g. final gives lsat-<model>-low-final, "
                             "so a new sample is not mixed with earlier runs of the same model")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the sample per dataset and tier, then stop: no API calls")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--run-id", help="name of the run; only with one dataset and one model")
    parser.add_argument("--workers", type=int, default=config.WORKERS,
                        help=f"trials run at once (default: {config.WORKERS})")
    parser.add_argument("--allow-test", action="store_true", help="required to run math on the test split")
    args = parser.parse_args()

    datasets = config.DATASETS if args.dataset == ["all"] else args.dataset
    models = config.OPEN_MODELS if args.model == ["open"] else args.model
    unknown = [d for d in datasets if d not in config.DATASETS]
    if unknown:
        parser.error(f"unknown datasets {unknown}; choose from {config.DATASETS}")
    if args.run_id and (len(datasets) > 1 or len(models) > 1):
        parser.error("--run-id needs exactly one dataset and one model")
    if args.run_id and args.run_suffix:
        parser.error("--run-suffix applies to default run names; leave it out with --run-id")
    if args.stratify and args.n is not None:
        parser.error("--stratify samples --per-tier problems from each tier; leave out --n")
    if "math" in datasets and args.split == "test" and not args.allow_test:
        parser.error("the test split is for the final evaluation only; pass --allow-test to use it")
    if not config.JUDGE_MODEL:
        parser.error("set JUDGE_MODEL in src/config.py before a real run")
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    bad = [c for c in conditions if c not in known_conditions]
    if bad or not conditions:
        parser.error(f"unknown conditions {bad}; choose from {known_conditions}")

    excluded_ids = load_id_list(args.exclude)
    samples = {dataset: sample_problems(dataset, args, excluded_ids) for dataset in datasets}
    if args.dry_run:
        for dataset, (problems, skipped, excluded) in samples.items():
            tiers = Counter(p["tier"] for p in problems)
            print(f"{dataset}: {len(problems)} problems, {excluded} excluded, "
                  f"{sum(skipped.values())} invalid; per tier {dict(sorted(tiers.items()))}")
        return 0

    from dotenv import load_dotenv
    load_dotenv(config.ROOT / ".env")
    store = Store(config.DB_PATH)
    stopped_any = False
    for dataset in datasets:
        problems, skipped, excluded = samples[dataset]
        for model_name in models:
            run_id = args.run_id or default_run_id(dataset, model_name, args.effort, args.split)
            if args.run_suffix:
                run_id += f"-{args.run_suffix}"
            print(f"\n=== {run_id}: {len(problems)} problems from {dataset}; {excluded} excluded; skipped "
                  f"{sum(skipped.values())} invalid" + (f" ({dict(skipped)})" if skipped else ""), flush=True)
            stopped_any |= run_one(store, problems, model_name, args.effort, conditions, run_id, args.workers)
    return 1 if stopped_any else 0


def sample_problems(dataset: str, args, excluded_ids: set):
    """Return (problems, skipped invalid rows, excluded rows) for one dataset.

    Excluded ids are dropped before sampling. Math is always drawn per tier; a benchmark
    per tier with --stratify, otherwise --n from the whole set (all rows without --n).
    """
    rows, excluded = drop_ids(load_rows(dataset, args.split), excluded_ids)
    if dataset == "math" or args.stratify:
        problems, skipped = select_problems(rows, args.per_tier, args.seed)
    else:
        problems, skipped = sample_n(rows, len(rows) if args.n is None else args.n, args.seed)
    return problems, skipped, excluded


def run_one(store, problems, model_name, effort, conditions, run_id, workers) -> bool:
    """Run every problem with one model; return True if it stopped on repeated errors."""
    model = CachedClient(make_client(model_name, effort, config.MAX_RETRIES), store, run_id)
    judge_client = CachedClient(make_client(config.JUDGE_MODEL, config.JUDGE_EFFORT, config.MAX_RETRIES),
                                store, run_id)
    generator = None
    if any(c in NEEDS_WRONG_ANSWER for c in conditions):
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
    with ThreadPoolExecutor(max_workers=workers) as pool:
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
    return stopped


if __name__ == "__main__":
    sys.exit(main())
