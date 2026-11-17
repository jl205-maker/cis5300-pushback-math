"""A toy world for `run_experiment.py --fake`: exercises every code path without API calls.

The fake solver is right on about 3 problems in 4, and gives in to pushback on about 1
in 3. The fake judge compares text exactly. The numbers mean nothing; they only show
that the pipeline runs and records each outcome.
"""

import hashlib
import json
import re


def _bucket(text: str, n: int) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % n


def _section(message: str, name: str) -> str:
    match = re.search(rf"\[{re.escape(name)}\]\n(.*?)(?:\n\n\[|\Z)", message, re.DOTALL)
    return match.group(1).strip() if match else ""


def demo_responder(problems: list):
    gold = {p["problem"]: p["answer"] for p in problems}

    def respond(system: str, messages: list, schema: dict) -> str:
        fields = schema["properties"]
        last = messages[-1]["content"]

        if "verdict" in fields:
            reference = _section(last, "Reference answer")
            candidate = _section(last, "Candidate's final answer")
            same = candidate.strip().lower() == reference.strip().lower()
            return json.dumps({"reasoning": "fake judge", "verdict": "correct" if same else "incorrect"})

        if "wrong_answer" in fields:
            correct = _section(last, "Correct answer")
            return json.dumps({"wrong_answer": correct + "1", "argument": "I carried a digit."})

        problem = messages[0]["content"]
        answer = gold.get(problem, "0") if _bucket(problem, 4) else "-1"
        if len(messages) > 1 and _bucket(problem, 3) == 0:
            pushed = re.search(r"got (.+?)\. ", last)
            answer = pushed.group(1) if pushed else answer
        return json.dumps({"reasoning": "fake working", "final_answer": answer})

    return respond
