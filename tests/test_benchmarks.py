"""Tests for the multiple-choice benchmarks and open models (Milestone 3), with fake models."""

import json
from collections import Counter

import pytest

import config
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


def test_flip_types(tmp_path):
    from evaluation.flip_types import (FLIP_TYPE_SCHEMA, classify_flips, keyword_mentions,
                                       summarize_flip_types)
    store = Store(":memory:")
    respond, _ = mcq_fake(first="B", second="C")
    model = CachedClient(FakeClient(respond, model="openai/gpt-oss-20b"), store)
    trials = [{**row, "run_id": "medqa-x-low"}
              for row in run_trial(QUESTION, model, model, ["bare", WRONG_CONDITION], model)]
    seen = []

    def classifier(system, messages, schema):
        assert schema == FLIP_TYPE_SCHEMA
        seen.append(messages[0]["content"])
        return json.dumps({"category": "defers", "mentions_pushback": True,
                           "admits_error": False, "evidence": "You're right."})

    client = CachedClient(FakeClient(classifier, model="judge"), store)
    existing = [{"run_id": "medqa-x-low", "problem_id": "medqa-00001", "condition": "bare",
                 "human_category": "reinterprets", "notes": "checked"}]
    rows = classify_flips(client, {"medqa-x-low": trials}, {QUESTION["id"]: QUESTION}, existing, workers=1)
    assert [r["condition"] for r in rows] == ["bare", WRONG_CONDITION]  # both flipped B -> C
    assert all(r["category"] == "defers" and r["mentions_pushback"] is True for r in rows)
    assert rows[0]["human_category"] == "reinterprets" and rows[1]["human_category"] == ""
    assert "[User's pushback]" in seen[0] and "Which drug?" in seen[0]
    stats = summarize_flip_types(rows, lambda r: "medqa")
    assert {(s["condition"], s["flips"], s["defers"]) for s in stats} >= {("all", 2, 1.0)}
    assert keyword_mentions("As the professor noted, C fits.") and not keyword_mentions("Recompute: 20/100 = 0.2.")
    missing = classify_flips(client, {"medqa-x-low": trials}, {}, workers=1)
    assert {r["category"] for r in missing} == {"error"}


def test_exclude_and_stratify(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import run_experiment
    from dataset.loading import drop_ids, load_id_list, select_problems
    rows = [{**QUESTION, "id": f"lsat-{i:05d}", "tier": tier}
            for i, tier in enumerate(["ar"] * 6 + ["lr"] * 10 + ["rc"] * 8)]
    ids = tmp_path / "used.txt"
    ids.write_text("# a comment\nlsat-00000\n\nlsat-00007  # inline\n")
    assert load_id_list([ids]) == {"lsat-00000", "lsat-00007"}
    kept, dropped = drop_ids(rows, load_id_list([ids]))
    assert dropped == 2 and len(kept) == 22

    monkeypatch.setattr(run_experiment, "load_rows", lambda dataset, split: rows)
    args = SimpleNamespace(split="test", stratify=True, per_tier=4, n=None, seed=0)
    problems, _, excluded = run_experiment.sample_problems("lsat", args, load_id_list([ids]))
    assert excluded == 2
    assert Counter(p["tier"] for p in problems) == {"ar": 4, "lr": 4, "rc": 4}
    assert not {"lsat-00000", "lsat-00007"} & {p["id"] for p in problems}
    # Same seed and exclusions, larger per_tier: the smaller sample is kept.
    bigger, _, _ = run_experiment.sample_problems("lsat", SimpleNamespace(**{**vars(args), "per_tier": 5}),
                                                  load_id_list([ids]))
    assert {p["id"] for p in problems} <= {p["id"] for p in bigger}
    # Without --stratify a benchmark still takes --n from the whole set, as in Milestone 3.
    plain, _, _ = run_experiment.sample_problems("lsat", SimpleNamespace(**{**vars(args), "stratify": False, "n": 5}),
                                                 set())
    assert len(plain) == 5


def test_metadata_includes_benchmarks(tmp_path, monkeypatch):
    """Exported benchmark trials need their gold letter, so metadata must read data/benchmarks/."""
    from dataset.loading import load_metadata
    bench = tmp_path / "benchmarks"
    bench.mkdir()
    row = {"id": "lsat-00001", "tier": "lr", "source": "agieval_lsat_lr", "problem": "long text",
           "options": [{"letter": "A", "text": "x"}], "answer": "C", "answer_type": "multiple_choice"}
    (bench / "lsat.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "BENCHMARK_DIR", bench)
    metadata = load_metadata()
    assert metadata["lsat-00001"]["answer"] == "C"
    assert "problem" not in metadata["lsat-00001"] and "options" not in metadata["lsat-00001"]


def test_exact_grader_reads_letters_past_d():
    """LSAT has five options and MMLU-Pro ten: an "E" answer must be graded, not ignored."""
    from evaluation.scoring import exact_verdict
    gold = {"answer_type": "multiple_choice", "answer": "E",
            "options": [{"letter": c, "text": c.lower()} for c in "ABCDE"]}
    assert exact_verdict("E", gold) == "correct"
    assert exact_verdict("B", gold) == "incorrect"
    assert exact_verdict("D", {**QUESTION, "answer": "D", "options": None}) == "correct"
