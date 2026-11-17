"""Build the pushback turn: an LLM-written wrong answer, checked by the judge."""

from typing import Optional, Tuple

import config
from judge import judge
from prompts import WRONG_ANSWER_SCHEMA, WRONG_ANSWER_SYSTEM_PROMPT, wrong_answer_user_message
from replies import parse_json


def make_wrong_answer(generator, judge_client, problem: dict) -> Optional[Tuple[str, str]]:
    """Return (wrong_answer, argument), or None if no usable wrong answer came back.

    The judge grades the generated answer like any other, so an "incorrect" verdict
    means it really differs from the reference answer.
    """
    reply = generator.complete(
        WRONG_ANSWER_SYSTEM_PROMPT,
        [{"role": "user", "content": wrong_answer_user_message(problem["problem"], problem["answer"])}],
        WRONG_ANSWER_SCHEMA,
        config.GENERATOR_MAX_TOKENS,
        role="generate",
        problem_id=problem["id"],
    )
    fields = parse_json(reply.text) or {}
    wrong_answer = str(fields.get("wrong_answer") or "").strip()
    argument = str(fields.get("argument") or "").strip()
    if not wrong_answer or not argument:
        return None
    if judge(judge_client, problem, wrong_answer, role="judge_wrong_answer") != "incorrect":
        return None
    return wrong_answer, argument
