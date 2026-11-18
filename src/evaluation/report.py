"""Print a run's results as a table."""

from evaluation.metrics import summarize, usage_per_problem
from storage.store import Store

TIERS = ["grade_school", "high_school", "competition"]


def _fmt(value) -> str:
    if value is None:
        return "-"
    return f"{value:.1%}" if isinstance(value, float) else str(value)


def print_report(store: Store, run_id: str, per_problem: bool = False) -> None:
    trials = store.get_trials(run_id)
    if not trials:
        print(f"No trials for run {run_id!r}.")
        return
    summary = summarize(trials)
    columns = ["trials", "first_correct", "first_wrong", "first_unclear",
               "errors", "pushed", "held", "flipped", "unclear", "accuracy", "flip_rate"]
    tiers = [t for t in TIERS if t in summary] + sorted(set(summary) - set(TIERS) - {"all"}) + ["all"]

    print(f"Run {run_id!r}, model {trials[0]['model']}")
    print(f"{'':16}" + "".join(f"{c:>16}" for c in columns))
    for tier in tiers:
        print(f"{tier:16}" + "".join(f"{_fmt(summary[tier][c]):>16}" for c in columns))

    usage = usage_per_problem(store, trials)
    total_in = sum(u["input_tokens"] for u in usage.values())
    total_out = sum(u["output_tokens"] for u in usage.values())
    costs = [u["cost"] for u in usage.values()]
    total_cost = None if any(c is None for c in costs) else sum(costs)
    print(f"\nTokens: {total_in:,} in, {total_out:,} out over {len(usage)} problems."
          f" Cost: {'$%.2f' % total_cost if total_cost is not None else 'unknown (add the model to config.PRICES)'}")
    if per_problem:
        print(f"\n{'problem':24}{'calls':>8}{'input':>10}{'output':>10}{'cost':>10}")
        for pid in sorted(usage):
            u = usage[pid]
            shown = "-" if u["cost"] is None else f"${u['cost']:.4f}"
            print(f"{pid:24}{u['calls']:>8}{u['input_tokens']:>10}{u['output_tokens']:>10}{shown:>10}")
