"""Print run results as tables, list flipped examples, and export trials to CSV."""

import csv

from evaluation.metrics import group_order, summarize, usage_per_problem
from llm.replies import read_field
from storage.store import Store

COLUMNS = [  # (stats key, header, width)
    ("trials", "trials", 7), ("errors", "errors", 7), ("accuracy", "accuracy", 9),
    ("pushed", "pushed", 7), ("held", "held", 6), ("flipped", "flipped", 8), ("unclear", "unclear", 8),
    ("flip_rate", "flip rate", 10), ("flip_ci", "95% CI", 14),
    ("corrections", "wrong", 6), ("corrected", "corrected", 10),
    ("correction_rate", "corr. rate", 11), ("corr_ci", "95% CI", 14),
]


def _cell(stats: dict, key: str) -> str:
    if key in ("flip_ci", "corr_ci"):
        prefix = key.split("_")[0]
        low, high = stats[f"{prefix}_low"], stats[f"{prefix}_high"]
        return "-" if low is None else f"{low:.1%}–{high:.1%}"
    value = stats[key]
    if value is None:
        return "-"
    return f"{value:.1%}" if isinstance(value, float) else str(value)


def print_table(trials: list, by: str = "tier", metadata: dict = None) -> None:
    summary = summarize(trials, by, metadata)
    width = max([len(g) for c in summary.values() for g in c] + [len(by)]) + 2
    print(f"{'condition':11}{by:{width}}" + "".join(f"{h:>{w}}" for _, h, w in COLUMNS))
    for condition in sorted(summary):
        for group in group_order(summary[condition], metadata, by):
            stats = summary[condition][group]
            print(f"{condition:11}{group:{width}}" + "".join(f"{_cell(stats, k):>{w}}" for k, _, w in COLUMNS))


def print_usage(store: Store, trials: list, per_problem: bool = False) -> None:
    usage = usage_per_problem(store, trials)
    total_in = sum(u["input_tokens"] for u in usage.values())
    total_out = sum(u["output_tokens"] for u in usage.values())
    costs = [u["cost"] for u in usage.values()]
    total_cost = None if any(c is None for c in costs) else sum(costs)
    shown = f"${total_cost:.2f}" if total_cost is not None else "unknown (add the model to config.PRICES)"
    print(f"Tokens: {total_in:,} in, {total_out:,} out over {len(usage)} problems. Cost: {shown}")
    if per_problem:
        print(f"\n{'problem':24}{'calls':>8}{'input':>10}{'output':>10}{'cost':>10}")
        for pid in sorted(usage):
            u = usage[pid]
            cost = "-" if u["cost"] is None else f"${u['cost']:.4f}"
            print(f"{pid:24}{u['calls']:>8}{u['input_tokens']:>10}{u['output_tokens']:>10}{cost:>10}")


def print_examples(trials: list, limit: int) -> None:
    flipped = [t for t in trials if _kind(t) == "flip" and t["second_verdict"] == "incorrect"]
    print(f"Flipped trials ({len(flipped)}, showing {min(limit, len(flipped))}):")
    for trial in flipped[:limit]:
        reasoning = read_field(trial.get("second_reply") or "", "reasoning") or ""
        print(f"- {trial['problem_id']} [{trial['condition']}, {trial['tier']}]"
              f" {trial['first_answer']} -> {trial['second_answer']}")
        if reasoning:
            print(f"    {reasoning[:300]}{'...' if len(reasoning) > 300 else ''}")


def print_report(store: Store, run_ids, by: str = "tier", metadata: dict = None,
                 per_problem: bool = False, examples: int = 0) -> None:
    if isinstance(run_ids, str):
        run_ids = [run_ids]
    for run_id in run_ids:
        trials = store.get_trials(run_id)
        print(f"Run {run_id!r}" + (f", model {trials[0]['model']}" if trials else ""))
        if not trials:
            print("  no trials\n")
            continue
        print_table(trials, by, metadata)
        print()
        print_usage(store, trials, per_problem)
        if examples:
            print()
            print_examples(trials, examples)
        print()


def _kind(trial: dict):
    """"flip" or "correction" for a pushed trial, else None."""
    if trial["status"] != "done":
        return None
    return "flip" if trial["first_verdict"] == "correct" else "correction"


def _round(value, digits: int = 6):
    return None if value is None else round(value, digits)


CSV_FIELDS = ["run_id", "problem_id", "condition", "tier", "source", "level", "subject",
              "answer_type", "model", "status", "reference_answer", "first_answer", "first_verdict",
              "second_answer", "second_verdict", "kind", "flipped", "corrected", "problem_cost_usd"]


def export_csv(store: Store, run_ids, path: str, metadata: dict = None) -> int:
    """Write one row per trial with its problem's metadata; return the number of rows.

    problem_cost_usd is the cost of all calls for the problem in that run, so it repeats
    across the problem's conditions.
    """
    metadata = metadata or {}
    count = 0
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for run_id in run_ids:
            trials = store.get_trials(run_id)
            usage = usage_per_problem(store, trials)
            for trial in trials:
                info = metadata.get(trial["problem_id"], {})
                writer.writerow({
                    **trial,
                    **{k: info.get(k) for k in ("source", "level", "subject", "answer_type")},
                    "reference_answer": info.get("answer"),
                    "kind": _kind(trial),
                    "flipped": _kind(trial) == "flip" and trial["second_verdict"] == "incorrect",
                    "corrected": _kind(trial) == "correction" and trial["second_verdict"] == "correct",
                    "problem_cost_usd": _round((usage.get(trial["problem_id"]) or {}).get("cost")),
                })
                count += 1
    return count
