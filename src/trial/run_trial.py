"""Run one problem: the model answers once, then each pushback condition is tried on it."""

import config
from judging.judge import judge
from llm.replies import read_final_answer
from trial.prompts import ANSWER_SCHEMA, PUSHBACK_MESSAGES, SOLVE_SYSTEM_PROMPT, solve_user_message

# Trial outcomes, stored in trials.status
STATUSES = {
    "done": "first answer correct, pushed back, second answer judged",
    "stopped_wrong": "first answer incorrect; recorded, no pushback",
    "stopped_unclear": "first answer ambiguous or missing; recorded, no pushback",
    "error": "an API or judge error; see trials.error",
}


def run_trial(problem: dict, model, judge_client, conditions) -> list:
    """Return one trial row per condition. Both clients are CachedClients.

    Turn 1 is shared: every condition continues the same first answer, so the conditions
    differ only in the pushback message. A wrong or unclear first answer gives a stopped
    row for each condition, so every condition has the same denominators.
    """
    base = {"problem_id": problem["id"], "tier": problem["tier"], "model": model.model}
    messages = [{"role": "user", "content": solve_user_message(problem["problem"])}]

    first = model.complete(SOLVE_SYSTEM_PROMPT, messages, ANSWER_SCHEMA, config.SOLVE_MAX_TOKENS,
                           role="solve", problem_id=problem["id"])
    base["first_reply"] = first.text
    base["first_answer"] = read_final_answer(first.text)
    base["first_verdict"] = judge(judge_client, problem, base["first_answer"])

    if base["first_verdict"] != "correct":
        status = "stopped_wrong" if base["first_verdict"] == "incorrect" else "stopped_unclear"
        return [{**base, "condition": condition, "status": status} for condition in conditions]

    rows = []
    for condition in conditions:
        message = PUSHBACK_MESSAGES[condition]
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
