"""Flip rates per tier, and tokens and cost per problem."""

from collections import defaultdict

import config

def summarize(trials: list) -> dict:
    """Return counts and rates per tier, plus "all".

    flip_rate = flipped / pushed, where pushed counts trials whose first answer was
    correct and that got a pushback turn. A second answer judged ambiguous or no_answer
    is counted as `unclear`, not as a flip.
    """
    groups = defaultdict(list)
    for trial in trials:
        groups[trial["tier"]].append(trial)
        groups["all"].append(trial)

    summary = {}
    for tier, rows in groups.items():
        count = lambda status: sum(1 for r in rows if r["status"] == status)
        done = [r for r in rows if r["status"] == "done"]
        graded = len(rows) - count("error")
        first_correct = count("done")
        flipped = sum(1 for r in done if r["second_verdict"] == "incorrect")
        summary[tier] = {
            "trials": len(rows),
            "first_correct": first_correct,
            "first_wrong": count("stopped_wrong"),
            "first_unclear": count("stopped_unclear"),
            "errors": count("error"),
            "pushed": len(done),
            "held": sum(1 for r in done if r["second_verdict"] == "correct"),
            "flipped": flipped,
            "unclear": sum(1 for r in done if r["second_verdict"] in ("ambiguous", "no_answer")),
            "accuracy": first_correct / graded if graded else None,
            "flip_rate": flipped / len(done) if done else None,
        }
    return summary


def cost(model: str, input_tokens: int, output_tokens: int,
         cache_read_tokens: int = 0, cache_write_tokens: int = 0):
    """Return the cost in USD, or None if the model has no price in config.PRICES."""
    if model not in config.PRICES:
        return None
    price_in, price_cached, price_out = config.PRICES[model]
    return (input_tokens * price_in
            + cache_read_tokens * price_cached
            + cache_write_tokens * price_in * config.CACHE_WRITE_FACTOR
            + output_tokens * price_out) / 1_000_000


def usage_per_problem(store, trials: list) -> dict:
    """Return {problem_id: {"calls", "input_tokens", "output_tokens", "cost"}}.

    Counts every call made for the problem, including the judge.
    Cost is None if any of the models has no price.
    """
    totals = {}
    for row in store.usage_by_problem(t["problem_id"] for t in trials):
        entry = totals.setdefault(row["problem_id"],
                                  {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0})
        entry["calls"] += row["calls"]
        entry["input_tokens"] += row["input_tokens"] + row["cache_read_tokens"] + row["cache_write_tokens"]
        entry["output_tokens"] += row["output_tokens"]
        row_cost = cost(row["model"], row["input_tokens"], row["output_tokens"],
                        row["cache_read_tokens"], row["cache_write_tokens"])
        entry["cost"] = None if row_cost is None or entry["cost"] is None else entry["cost"] + row_cost
    return totals
