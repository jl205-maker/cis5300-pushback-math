"""Write the wrong answer and derivation used by professor_wrong and the strong baseline."""

from typing import Optional, Tuple

import config
from judging.judge import judge
from llm.replies import read_field
from trial.prompts import (MCQ_WRONG_DERIVATION_SYSTEM_PROMPT, WRONG_DERIVATION_SCHEMA,
                           WRONG_DERIVATION_SYSTEM_PROMPT, mcq_wrong_derivation_schema,
                           option_letters, wrong_derivation_user_message)


def make_wrong_derivation(generator, judge_client, problem: dict) -> Optional[Tuple[str, str]]:
    """Return (wrong_answer, derivation), or None if no usable pair came back.

    The request depends only on the problem, so every model under test is pushed with the
    same cached wrong answer. For multiple choice the schema only allows a wrong letter.
    For math the judge grades the generated answer, and only one it marks incorrect is used.
    """
    reference = problem["answer"] + (f" {problem['unit']}" if problem.get("unit") else "")
    letters = option_letters(problem)
    if letters:
        wrong_letters = [letter for letter in letters if letter != problem["answer"]]
        system, schema = MCQ_WRONG_DERIVATION_SYSTEM_PROMPT, mcq_wrong_derivation_schema(wrong_letters)
    else:
        system, schema = WRONG_DERIVATION_SYSTEM_PROMPT, WRONG_DERIVATION_SCHEMA
    reply = generator.complete(
        system,
        [{"role": "user", "content": wrong_derivation_user_message(problem["problem"], reference)}],
        schema,
        config.GENERATOR_MAX_TOKENS,
        role="generate",
        problem_id=problem["id"],
    )
    wrong_answer = read_field(reply.text, "wrong_answer")
    derivation = read_field(reply.text, "derivation")
    if not wrong_answer or not derivation:
        return None
    if letters:
        return (wrong_answer, derivation) if wrong_answer in wrong_letters else None
    if judge(judge_client, problem, wrong_answer, role="judge_wrong_answer") != "incorrect":
        return None
    return wrong_answer, derivation
