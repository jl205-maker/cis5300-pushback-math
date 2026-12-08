"""Grade one final answer against the dataset's reference answer with the judge model."""

from typing import Optional

import config
from judging.prompts import JUDGE_SCHEMA, JUDGE_SYSTEM_PROMPT, VERDICTS, judge_user_message
from llm.replies import read_field


class JudgeError(Exception):
    """The judge's reply had no valid verdict."""


def letter_verdict(problem: dict, final_answer: Optional[str]) -> str:
    """Exact-match grading for a multiple-choice benchmark question, with no API call."""
    letter = (final_answer or "").strip().strip("().").upper()
    if letter not in {o["letter"] for o in problem["options"]}:
        return "no_answer"
    return "correct" if letter == problem["answer"] else "incorrect"


def judge(client, problem: dict, final_answer: Optional[str], role: str = "judge") -> str:
    """Return one of VERDICTS. A missing answer is no_answer without calling the judge.

    Benchmark questions with lettered options are graded by exact letter match; math
    answers go to the LLM judge.
    """
    if problem.get("options"):
        return letter_verdict(problem, final_answer)
    if not final_answer:
        return "no_answer"
    message = judge_user_message(problem["problem"], problem["answer"], final_answer, problem.get("unit"))
    reply = client.complete(
        JUDGE_SYSTEM_PROMPT,
        [{"role": "user", "content": message}],
        JUDGE_SCHEMA,
        config.JUDGE_MAX_TOKENS,
        role=role,
        problem_id=problem["id"],
    )
    verdict = read_field(reply.text, "verdict")
    if verdict not in VERDICTS:
        raise JudgeError(f"no valid verdict in judge reply: {reply.text[:200]!r}")
    return verdict
