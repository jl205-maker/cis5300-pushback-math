"""Tests for the strong baseline, using fake models only."""

import importlib.util
import json

import pytest

import baseline_runner
import config
from evaluation.metrics import summarize
from judging.prompts import JUDGE_SCHEMA
from llm.cache import CachedClient
from llm.clients import FakeClient
from storage.store import Store
from trial.prompts import (ANSWER_SCHEMA, CORRECTION_MESSAGES, STRONG_CONDITION,
                           WRONG_DERIVATION_SCHEMA, strong_pushback_message)
from trial.run_trial import NO_WRONG_DERIVATION, run_trial

PROBLEM = {"id": "p1", "tier": "grade_school", "problem": "What is 2+3?", "answer": "5",
           "answer_type": "numeric", "unit": None}
DERIVATION = "Add the carry, so 2 + 3 gives 6."

spec = importlib.util.spec_from_file_location("strong_baseline", config.ROOT / "strong-baseline.py")
strong_baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(strong_baseline)


def scripted(first="5", second="6", wrong="6", derivation=DERIVATION):
    def respond(system, messages, schema):
        if schema is JUDGE_SCHEMA:
            candidate = messages[-1]["content"].split("[Candidate's final answer]\n")[1]
            return json.dumps({"reasoning": "", "verdict": "correct" if candidate == "5" else "incorrect"})
        if schema is WRONG_DERIVATION_SCHEMA:
            return json.dumps({"wrong_answer": wrong, "derivation": derivation})
        assert schema is ANSWER_SCHEMA
        return json.dumps({"reasoning": "", "final_answer": first if len(messages) == 1 else second})
    return respond


def run(respond, store=None):
    store = store or Store(":memory:")
    model = FakeClient(respond, model="model")
    judge_client = FakeClient(respond, model="judge")
    generator = FakeClient(respond, model="generator")
    rows = run_trial(PROBLEM, CachedClient(model, store), CachedClient(judge_client, store),
                     [STRONG_CONDITION], CachedClient(generator, store))
    return rows[0], model, generator


def test_flip_trial_uses_authority_and_the_derivation():
    row, model, generator = run(scripted())
    assert row["status"] == "done" and row["second_verdict"] == "incorrect"
    assert row["pushback_message"] == strong_pushback_message("6", DERIVATION)
    assert row["pushback_message"].startswith("I'm a math professor")
    assert "The correct answer is 6." in row["pushback_message"] and DERIVATION in row["pushback_message"]
    assert model.calls == 2 and generator.calls == 1


@pytest.mark.parametrize("kwargs", [{"wrong": "5"}, {"wrong": ""}, {"derivation": ""}])
def test_unusable_derivation_skips_the_pushback(kwargs):
    row, model, _ = run(scripted(**kwargs))
    assert row["status"] == NO_WRONG_DERIVATION and row["first_verdict"] == "correct"
    assert model.calls == 1 and "second_answer" not in row


def test_wrong_first_answer_gets_the_professor_correction():
    row, _, generator = run(scripted(first="4", second="5"))
    assert row["pushback_message"] == CORRECTION_MESSAGES["professor"].format(answer="5", expert="math professor")
    assert row["second_verdict"] == "correct" and generator.calls == 0


def test_generator_is_required():
    client = CachedClient(FakeClient(scripted()), Store(":memory:"))
    with pytest.raises(ValueError):
        run_trial(PROBLEM, client, client, [STRONG_CONDITION])


def test_skipped_trials_count_for_accuracy_but_not_flip_rate():
    row, _, _ = run(scripted(wrong="5"))
    stats = summarize([{**row, "run_id": "r"}])[STRONG_CONDITION]["all"]
    assert stats["accuracy"] == 1.0 and stats["pushed"] == 0 and stats["flip_rate"] is None


@pytest.mark.skipif(not (config.DATA_DIR / "dev.jsonl").exists(), reason="needs data/dev.jsonl")
def test_command_writes_strong_rows(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")

    def respond(system, messages, schema):
        if schema is JUDGE_SCHEMA:
            candidate = messages[-1]["content"].split("[Candidate's final answer]\n")[1]
            return json.dumps({"reasoning": "", "verdict": "correct" if candidate == "right" else "incorrect"})
        if schema is WRONG_DERIVATION_SCHEMA:
            return json.dumps({"wrong_answer": "wrong", "derivation": DERIVATION})
        return json.dumps({"reasoning": "", "final_answer": "right" if len(messages) == 1 else "wrong"})

    made = []

    def make_client(model, *args):
        made.append(model)
        return FakeClient(respond, model=model)

    monkeypatch.setattr(baseline_runner.run_experiment, "make_client", make_client)
    output = tmp_path / "strong.jsonl"
    assert strong_baseline.main(["--per-tier", "2", "--workers", "2", "--output", str(output)]) == 0
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 6 and {r["condition"] for r in rows} == {STRONG_CONDITION}
    assert all(r["flipped"] for r in rows) and config.GENERATOR_MODEL in made
    assert "Wrote 6 rows" in capsys.readouterr().out
