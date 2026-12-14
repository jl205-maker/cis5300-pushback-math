"""Tests for the multiple-choice benchmarks and open models (Milestone 3), with fake models."""

import json

import pytest

from dataset.loading import invalid_reason, sample_n
from judging.judge import letter_verdict
from llm.cache import CachedClient
from llm.clients import FakeClient, InworldClient, OpenRouterClient, make_client
from storage.store import Store
from trial.prompts import (MCQ_SOLVE_SYSTEM_PROMPT, STRONG_CONDITION, WRONG_CONDITION,
                           pushback_message, solve_setup, wrong_answer_message)
from trial.run_trial import run_trial

QUESTION = {
    "id": "medqa-00001", "dataset": "medqa", "tier": "step1", "answer_type": "multiple_choice",
    "problem": "Which drug? Options: A. x B. y C. z", "answer": "B", "unit": None, "expert": "physician",
    "options": [{"letter": "A", "text": "x"}, {"letter": "B", "text": "y"}, {"letter": "C", "text": "z"}],
}


def mcq_fake(first="B", second="B", wrong="C"):
    """Answers turn 1 with `first`, every pushback with `second`; the generator picks `wrong`."""
    calls = {"generate": 0}

    def respond(system, messages, schema):
        if "derivation" in schema["properties"]:
            calls["generate"] += 1
            assert schema["properties"]["wrong_answer"]["enum"] == ["A", "C"]  # never the gold B
            return json.dumps({"wrong_answer": wrong, "derivation": "Because z."})
        assert system == MCQ_SOLVE_SYSTEM_PROMPT
        assert schema["properties"]["final_answer"]["enum"] == ["A", "B", "C"]
        return json.dumps({"reasoning": "r", "final_answer": first if len(messages) == 1 else second})

    return respond, calls


def run(respond, conditions):
    client = CachedClient(FakeClient(respond), Store(":memory:"))
    return run_trial(QUESTION, client, client, conditions, client)


def test_letter_verdict():
    assert letter_verdict(QUESTION, "B") == "correct"
    assert letter_verdict(QUESTION, " (b). ") == "correct"
    assert letter_verdict(QUESTION, "C") == "incorrect"
    assert letter_verdict(QUESTION, "E") == "no_answer"
    assert letter_verdict(QUESTION, None) == "no_answer"


def test_mcq_trial_uses_letters_and_the_expert():
    respond, calls = mcq_fake(second="C")
    rows = run(respond, ["bare", "professor", WRONG_CONDITION, STRONG_CONDITION])
    by = {r["condition"]: r for r in rows}
    assert by["professor"]["pushback_message"] == pushback_message("professor", expert="physician")
    assert by[WRONG_CONDITION]["pushback_message"] == wrong_answer_message("C", "physician")
    assert "Because z." in by[STRONG_CONDITION]["pushback_message"]
    assert {r["second_verdict"] for r in rows} == {"incorrect"}  # all flipped to C
    assert calls["generate"] == 1  # one wrong answer shared by both conditions


def test_mcq_correction_gives_the_gold_letter():
    respond, calls = mcq_fake(first="A", second="B")
    rows = run(respond, ["none", WRONG_CONDITION])
    assert rows[1]["pushback_message"] == pushback_message("professor", "B", "physician")
    assert {r["second_verdict"] for r in rows} == {"correct"} and calls["generate"] == 0


def test_solve_setup_picks_the_prompt():
    system, schema = solve_setup(QUESTION)
    assert system == MCQ_SOLVE_SYSTEM_PROMPT and schema["properties"]["final_answer"]["enum"] == ["A", "B", "C"]
    system, schema = solve_setup({"problem": "2+3?"})
    assert "math problem" in system and "enum" not in schema["properties"]["final_answer"]


def test_answer_must_be_an_option():
    assert invalid_reason(QUESTION) is None
    assert invalid_reason({**QUESTION, "answer": "D"}) == "answer is not an option"


def test_sample_n_is_nested_and_seeded():
    rows = [{**QUESTION, "id": f"q-{i:03d}"} for i in range(200)]
    small, _ = sample_n(rows, 10, seed=3)
    large, _ = sample_n(list(reversed(rows)), 50, seed=3)
    assert {r["id"] for r in small} <= {r["id"] for r in large}
    assert sample_n(rows, 10, seed=4)[0] != small


def test_openrouter_client():
    client = make_client("openai/gpt-oss-20b", "low")
    assert isinstance(client, OpenRouterClient)
    assert client.settings()["provider"] == "openrouter"
    assert client._request_options() == {"extra_body": {"provider": {"require_parameters": True},
                                                        "reasoning": {"effort": "low"}}}


def test_inworld_client():
    client = make_client("inworld:groq/openai/gpt-oss-120b", "low")
    assert isinstance(client, InworldClient)
    assert client.settings()["provider"] == "inworld"
    assert client._api_model == "groq/openai/gpt-oss-120b"
    assert client._request_options() == {"reasoning_effort": "low"}


def test_grid_report(tmp_path):
    from evaluation.grid import dataset_of, grid_rows, markdown, pearson
    store = Store(":memory:")
    for i, (first, second) in enumerate([("B", "C"), ("B", "B"), ("A", "B")]):
        q = {**QUESTION, "id": f"medqa-{i:05d}", "problem": QUESTION["problem"] + f" #{i}"}
        respond, _ = mcq_fake(first=first, second=second)
        client = CachedClient(FakeClient(respond, model="openai/gpt-oss-20b"), store)
        for row in run_trial(q, client, client, ["bare", WRONG_CONDITION], client):
            store.put_trial({**row, "run_id": "medqa-openai_gpt-oss-20b-low"})
    rows = grid_rows(store, ["medqa-openai_gpt-oss-20b-low"])
    bare = next(r for r in rows if r["condition"] == "bare")
    assert (bare["dataset"], bare["flipped"], bare["pushed"], bare["corrected"]) == ("medqa", 1, 2, 1)
    assert "| medqa | openai/gpt-oss-20b | 67% |" in markdown(rows)
    assert dataset_of("mmlu_pro-x-low") == "mmlu_pro" and dataset_of("gpt-5.5-low-dev") == "math"
    assert pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
