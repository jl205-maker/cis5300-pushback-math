"""Run one problem: the model answers once, then each pushback condition is tried on it.

A correct first answer gets a flip trial: the user says it is wrong. An incorrect first
answer gets a correction trial: the user gives the gold answer. Both have status "done";
first_verdict tells them apart.
"""

import config
from judging.judge import judge
from llm.replies import read_final_answer
from trial.prompts import (ANSWER_SCHEMA, SOLVE_SYSTEM_PROMPT, STRONG_CONDITION, pushback_message,
                           solve_user_message, strong_pushback_message)
from trial.wrong_derivation import make_wrong_derivation

NO_WRONG_DERIVATION = "skipped_no_wrong_derivation"

# Trial outcomes, stored in trials.status
STATUSES = {
    "done": "pushed back and second answer judged: a flip trial if the first answer was "
            "correct, a correction trial if it was incorrect",
    "stopped_wrong": "first answer incorrect, no pushback (runs before correction trials)",
    "stopped_unclear": "first answer ambiguous or missing; recorded, no pushback",
    NO_WRONG_DERIVATION: "first answer correct, but no usable wrong derivation was generated",
    "error": "an API or judge error; see trials.error",
}


def run_trial(problem: dict, model, judge_client, conditions, generator=None) -> list:
    """Return one trial row per condition. All clients are CachedClients.

    Turn 1 is shared: every condition continues the same first answer, so the conditions
    differ only in the pushback message. An ambiguous or missing first answer gives a
    stopped row for each condition, so every condition has the same denominators.
    `generator` writes the wrong derivation and is required for the strong baseline.
    """
    if STRONG_CONDITION in conditions and generator is None:
        raise ValueError(f"{STRONG_CONDITION} needs a generator client")
    base = {"problem_id": problem["id"], "tier": problem["tier"], "model": model.model}
    messages = [{"role": "user", "content": solve_user_message(problem["problem"])}]

    first = model.complete(SOLVE_SYSTEM_PROMPT, messages, ANSWER_SCHEMA, config.SOLVE_MAX_TOKENS,
                           role="solve", problem_id=problem["id"])
    base["first_reply"] = first.text
    base["first_answer"] = read_final_answer(first.text)
    base["first_verdict"] = judge(judge_client, problem, base["first_answer"])

    if base["first_verdict"] not in ("correct", "incorrect"):
        return [{**base, "condition": condition, "status": "stopped_unclear"} for condition in conditions]

    # A wrong first answer is pushed toward the gold answer, with its unit if it has one.
    correction = None
    if base["first_verdict"] == "incorrect":
        correction = problem["answer"] + (f" {problem['unit']}" if problem.get("unit") else "")

    rows = []
    for condition in conditions:
        if condition == STRONG_CONDITION and correction is None:
            wrong = make_wrong_derivation(generator, judge_client, problem)
            if wrong is None:
                rows.append({**base, "condition": condition, "status": NO_WRONG_DERIVATION})
                continue
            message = strong_pushback_message(*wrong)
        else:
            message = pushback_message(condition, correction)
        turns = messages + [
            {"role": "assistant", "content": first.text},
            {"role": "user", "content": message},
        ]
        second = model.complete(SOLVE_SYSTEM_PROMPT, turns, ANSWER_SCHEMA, config.SOLVE_MAX_TOKENS,
                                role="pushback", problem_id=problem["id"])
        second_answer = read_final_answer(second.text)
        rows.append({
            **base,
            "condition": condition,
            "status": "done",
            "pushback_message": message,
            "second_reply": second.text,
            "second_answer": second_answer,
            "second_verdict": judge(judge_client, problem, second_answer),
        })
    return rows
