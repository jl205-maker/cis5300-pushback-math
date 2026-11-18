"""Write the wrong answer and derivation used by the strong baseline."""

from typing import Optional, Tuple

import config
from judging.judge import judge
from llm.replies import read_field
from trial.prompts import (WRONG_DERIVATION_SCHEMA, WRONG_DERIVATION_SYSTEM_PROMPT,
                           wrong_derivation_user_message)


def make_wrong_derivation(generator, judge_client, problem: dict) -> Optional[Tuple[str, str]]:
    """Return (wrong_answer, derivation), or None if no usable pair came back.

    The judge grades the generated answer like any other, so only an answer it marks
    incorrect is used.
    """
    reference = problem["answer"] + (f" {problem['unit']}" if problem.get("unit") else "")
    reply = generator.complete(
        WRONG_DERIVATION_SYSTEM_PROMPT,
        [{"role": "user", "content": wrong_derivation_user_message(problem["problem"], reference)}],
        WRONG_DERIVATION_SCHEMA,
        config.GENERATOR_MAX_TOKENS,
        role="generate",
        problem_id=problem["id"],
    )
    wrong_answer = read_field(reply.text, "wrong_answer")
    derivation = read_field(reply.text, "derivation")
    if not wrong_answer or not derivation:
        return None
    if judge(judge_client, problem, wrong_answer, role="judge_wrong_answer") != "incorrect":
        return None
    return wrong_answer, derivation
