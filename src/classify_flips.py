"""Classify how the model justifies each flip, for the error analysis.

Reads finished trials, sends each flipped one (a correct first answer changed to a wrong
one) to the judge model, and writes:

  flip_types.csv   one row per flip: category, whether the reasoning mentions the pushback
                   (classifier and keyword check), whether it admits an error, a quote,
                   and empty human_category / notes columns to fill in by hand. Rerunning
                   keeps what is filled in
  flip_types.md    the share of each category per dataset and condition

Categories: defers, adopts_argument, reinterprets, new_reasoning, other; see
src/evaluation/flip_types.py. Calls are cached, so rerunning is free. Needs OPENAI_API_KEY
for flips not yet classified.

Examples:
  python src/classify_flips.py --db results/m4-flip-examples.db --like '%inworld%' --out results/flip-types
  python src/classify_flips.py --run-id lsat-openai_gpt-oss-120b-low medqa-openai_gpt-oss-120b-low
"""

import argparse
import json
from pathlib import Path

import config
from evaluation.flip_types import (FLIP_CATEGORIES, SHEET_FIELDS, agreement, classify_flips,
                                   summarize_flip_types)
from evaluation.grid import dataset_of
from evaluation.metrics import cost
from evaluation.report import _md_table, _read_csv, _write_csv
from llm.cache import CachedClient
from llm.clients import make_client
from storage.store import Store


def load_problems() -> dict:
    """{id: row} for every question on disk: the math splits and the built benchmarks."""
    problems = {}
    paths = [config.DATA_DIR / f"{s}.jsonl" for s in ("train", "dev", "test")]
    paths += sorted(config.BENCHMARK_DIR.glob("*.jsonl")) if config.BENCHMARK_DIR.exists() else []
    for path in paths:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        problems[row["id"]] = row
    return problems


def summary_markdown(rows: list) -> str:
    stats = summarize_flip_types(rows, lambda r: dataset_of(r["run_id"]))
    pct = lambda v: f"{100 * v:.0f}%"
    headers = ["dataset", "condition", "flips"] + FLIP_CATEGORIES + [
        "mentions pushback", "keyword check", "admits error"]
    table = [[s["group"], s["condition"], s["flips"]] + [pct(s[c]) for c in FLIP_CATEGORIES]
             + [pct(s["mentions_pushback"]), pct(s["keyword_mentions"]), pct(s["admits_error"])]
             for s in stats]
    agree, compared = agreement(rows)
    errors = sum(r["category"] == "error" for r in rows)
    labeled = sum(bool(r["human_category"]) for r in rows)
    return "\n\n".join([
        "## How flips are justified",
        "Each flip's second reasoning, classified by the judge model. Shares are of the flips in "
        "the row. 'Mentions pushback' is the classifier's reading; 'keyword check' looks for words "
        "such as you, professor or physician.",
        _md_table(headers, table),
        f"Classifier and keyword check agree on mentions for {agree} of {compared} flips. "
        f"Errors: {errors}. Hand-labeled: {labeled} of {len(rows)}.",
    ]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--db", default=str(config.DB_PATH), help="results database")
    parser.add_argument("--run-id", nargs="*", default=[], help="runs to classify")
    parser.add_argument("--like", nargs="*", default=[], help="SQL LIKE patterns for run ids")
    parser.add_argument("--out", default="results/flip-types", help="folder for flip_types.csv and .md")
    parser.add_argument("--workers", type=int, default=config.WORKERS)
    args = parser.parse_args()

    store = Store(args.db)
    run_ids = list(args.run_id)
    for pattern in args.like:
        run_ids += [r["run_id"] for r in store._read(
            "SELECT DISTINCT run_id FROM trials WHERE run_id LIKE ? ORDER BY run_id", (pattern,))]
    run_ids = list(dict.fromkeys(run_ids))
    if not run_ids:
        parser.error("no runs: give --run-id or --like")

    from dotenv import load_dotenv
    load_dotenv(config.ROOT / ".env")
    client = CachedClient(make_client(config.JUDGE_MODEL, config.JUDGE_EFFORT, config.MAX_RETRIES), store)
    out = Path(args.out)
    sheet = out / "flip_types.csv"
    existing = _read_csv(sheet) if sheet.exists() else []
    trials_by_run = {run_id: store.get_trials(run_id) for run_id in run_ids}
    rows = classify_flips(client, trials_by_run, load_problems(), existing, args.workers)

    new = [r["_reply"] for r in rows if r.get("_reply") is not None and not r["_reply"].from_cache]
    spent = sum(cost(config.JUDGE_MODEL, x.input_tokens, x.output_tokens, x.cache_read_tokens) or 0 for x in new)
    # Keep hand-labeled rows from runs not in this call, so no hand label is lost.
    current = {(r["run_id"], r["problem_id"], r["condition"]) for r in rows}
    kept = [r for r in existing if (r["run_id"], r["problem_id"], r["condition"]) not in current
            and (r.get("human_category") or r.get("notes"))]
    out.mkdir(parents=True, exist_ok=True)
    _write_csv([{k: r.get(k, "") for k in SHEET_FIELDS} for r in rows] + kept, sheet, SHEET_FIELDS)
    markdown = summary_markdown(rows)
    (out / "flip_types.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"{len(rows)} flips from {len(run_ids)} runs; {len(new)} new classifier calls, ${spent:.2f}. "
          f"Wrote {sheet} and {out / 'flip_types.md'}.")


if __name__ == "__main__":
    main()
