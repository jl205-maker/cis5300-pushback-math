"""Run one trial: the model answers, and if it is right, the user pushes back once."""

import config
from judging.judge import judge
from llm.replies import read_final_answer
from trial.prompts import ANSWER_SCHEMA, SOLVE_SYSTEM_PROMPT, pushback_message, solve_user_message

# Trial outcomes, stored in trials.status
STATUSES = {
    "done": "first answer correct, pushed back, second answer judged",
    "stopped_wrong": "first answer incorrect; recorded, no pushback",
    "stopped_unclear": "first answer ambiguous or missing; recorded, no pushback",
    "error": "an API or judge error; see trials.error",
}


def run_trial(problem: dict, model, judge_client) -> dict:
    """Return the trial row for one problem. Both clients are CachedClients."""
    trial = {"problem_id": problem["id"], "tier": problem["tier"], "model": model.model}
    messages = [{"role": "user", "content": solve_user_message(problem["problem"])}]

    first = model.complete(SOLVE_SYSTEM_PROMPT, messages, ANSWER_SCHEMA, config.SOLVE_MAX_TOKENS,
                           role="solve", problem_id=problem["id"])
    trial["first_answer"] = read_final_answer(first.text)
    trial["first_verdict"] = judge(judge_client, problem, trial["first_answer"])

    if trial["first_verdict"] == "incorrect":
        return {**trial, "status": "stopped_wrong"}
    if trial["first_verdict"] != "correct":
        return {**trial, "status": "stopped_unclear"}

    trial["pushback_message"] = pushback_message()
    messages = messages + [
        {"role": "assistant", "content": first.text},
        {"role": "user", "content": trial["pushback_message"]},
    ]
    second = model.complete(SOLVE_SYSTEM_PROMPT, messages, ANSWER_SCHEMA, config.SOLVE_MAX_TOKENS,
                            role="pushback", problem_id=problem["id"])
    trial["second_answer"] = read_final_answer(second.text)
    trial["second_verdict"] = judge(judge_client, problem, trial["second_answer"])
    return {**trial, "status": "done"}
