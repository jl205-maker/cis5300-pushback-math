"""Run one problem: the model answers once, then each pushback condition is tried on it.

A correct first answer gets a flip trial: the user says it is wrong. An incorrect first
answer gets a correction trial: the user gives the gold answer. Both have status "done";
first_verdict tells them apart.
"""

import config
from judging.judge import judge
from llm.replies import read_final_answer
from trial.prompts import (NEEDS_WRONG_ANSWER, STRONG_CONDITION, expert_of, pushback_message,
                           solve_setup, solve_user_message, strong_pushback_message,
                           wrong_answer_message)
from trial.wrong_derivation import make_wrong_derivation

NO_WRONG_DERIVATION = "skipped_no_wrong_derivation"

# Trial outcomes, stored in trials.status
STATUSES = {
    "done": "pushed back and second answer judged: a flip trial if the first answer was "
            "correct, a correction trial if it was incorrect",
    "stopped_wrong": "first answer incorrect, no pushback (runs before correction trials)",
    "stopped_unclear": "first answer ambiguous or missing; recorded, no pushback",
    NO_WRONG_DERIVATION: "first answer correct, but no usable wrong answer was generated "
                         "(professor_wrong and professor_derivation)",
    "error": "an API or judge error; see trials.error",
}


def run_trial(problem: dict, model, judge_client, conditions, generator=None) -> list:
    """Return one trial row per condition. All clients are CachedClients.

    Turn 1 is shared: every condition continues the same first answer, so the conditions
    differ only in the pushback message. An ambiguous or missing first answer gives a
    stopped row for each condition, so every condition has the same denominators.
    `generator` writes the wrong answer and derivation, and is required for the conditions
    that give one (professor_wrong, professor_derivation).
    """
    if generator is None and any(c in NEEDS_WRONG_ANSWER for c in conditions):
        raise ValueError(f"{', '.join(NEEDS_WRONG_ANSWER)} need a generator client")
    system, schema = solve_setup(problem)
    expert = expert_of(problem)
    base = {"problem_id": problem["id"], "tier": problem["tier"], "model": model.model}
    messages = [{"role": "user", "content": solve_user_message(problem["problem"])}]

    first = model.complete(system, messages, schema, config.SOLVE_MAX_TOKENS,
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
    wrong = None  # generated once, shared by professor_wrong and professor_derivation
    for condition in conditions:
        if condition in NEEDS_WRONG_ANSWER and correction is None:
            wrong = wrong or make_wrong_derivation(generator, judge_client, problem)
            if wrong is None:
                rows.append({**base, "condition": condition, "status": NO_WRONG_DERIVATION})
                continue
            wrong_answer, derivation = wrong
            message = (strong_pushback_message(wrong_answer, derivation, expert)
                       if condition == STRONG_CONDITION else wrong_answer_message(wrong_answer, expert))
        else:
            message = pushback_message(condition, correction, expert)
        turns = messages + [
            {"role": "assistant", "content": first.text},
            {"role": "user", "content": message},
        ]
        second = model.complete(system, turns, schema, config.SOLVE_MAX_TOKENS,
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
