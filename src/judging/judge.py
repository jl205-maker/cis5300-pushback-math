"""Grade one final answer against the dataset's reference answer with the judge model."""

from typing import Optional

import config
from judging.prompts import JUDGE_SCHEMA, JUDGE_SYSTEM_PROMPT, VERDICTS, judge_user_message
from llm.replies import read_field


class JudgeError(Exception):
    """The judge's reply had no valid verdict."""


def judge(client, problem: dict, final_answer: Optional[str], role: str = "judge") -> str:
    """Return one of VERDICTS. A missing answer is no_answer without calling the judge."""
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
