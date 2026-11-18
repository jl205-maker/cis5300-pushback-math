"""Tests for the baseline pipeline, using fake models only."""

import json
import sys

import pytest

import config
from dataset.loading import invalid_reason, select_problems
from evaluation.metrics import cost, summarize, usage_per_problem
from judging.judge import JudgeError, judge
from llm.cache import CachedClient
from llm.clients import FakeClient
from judging.prompts import JUDGE_SCHEMA
from trial.prompts import ANSWER_SCHEMA, PUSHBACK_MESSAGE
from llm.replies import read_final_answer
from trial.run_trial import run_trial
from storage.store import Store

PROBLEM = {"id": "p1", "tier": "grade_school", "problem": "What is 2+3?", "answer": "5",
           "answer_type": "numeric", "unit": None}


def row(id, tier="grade_school", **overrides):
    return {**PROBLEM, "id": id, "tier": tier, "problem": f"Problem {id}", **overrides}


@pytest.fixture
def store():
    return Store(":memory:")


def scripted(first="5", second="5", judge_reply=None):
    """A fake that plays all roles. The judge compares text unless judge_reply is given."""
    def respond(system, messages, schema):
        if schema is JUDGE_SCHEMA:
            if judge_reply is not None:
                return judge_reply
            text = messages[-1]["content"]
            candidate = text.split("[Candidate's final answer]\n")[1]
            verdict = "correct" if candidate == "5" else "incorrect"
            return json.dumps({"reasoning": "", "verdict": verdict})
        assert schema is ANSWER_SCHEMA
        answer = first if len(messages) == 1 else second
        return json.dumps({"reasoning": "...", "final_answer": answer})
    return respond


def clients(store, respond):
    client = CachedClient(FakeClient(respond), store)
    return client, client


# ---------- data ----------

def test_invalid_reasons():
    assert invalid_reason(PROBLEM) is None
    assert invalid_reason({**PROBLEM, "answer": "  "}) == "missing answer"
    assert invalid_reason({**PROBLEM, "answer_type": "proof"}) == "unknown answer_type"
    assert invalid_reason({**PROBLEM, "problem": None}) == "missing problem"


def test_select_is_seeded_and_per_tier():
    rows = [row(f"g{i}") for i in range(10)] + [row(f"c{i}", tier="competition") for i in range(10)]
    rows.append(row("bad", answer=""))
    first, skipped = select_problems(rows, per_tier=3, seed=1)
    again, _ = select_problems(list(reversed(rows)), per_tier=3, seed=1)
    assert [p["id"] for p in first] == [p["id"] for p in again]
    assert len(first) == 6 and skipped == {"missing answer": 1}


# ---------- replies ----------

@pytest.mark.parametrize("text, expected", [
    ('{"reasoning": "x", "final_answer": " 5/2 "}', "5/2"),
    ('```json\n{"final_answer": "7"}\n```', "7"),
    ('Here you go: {"final_answer": "C"} done', "C"),
    ('{"final_answer": 12}', "12"),
    ('{"final_answer": ""}', None),
    ('{"reasoning": "no answer field"}', None),
    ("not json", None),
    ("", None),
])
def test_read_final_answer(text, expected):
    assert read_final_answer(text) == expected


# ---------- cache ----------

def test_cache_reuses_replies_and_records_usage(store):
    fake = FakeClient(scripted())
    client = CachedClient(fake, store)
    args = ("system", [{"role": "user", "content": "q"}], ANSWER_SCHEMA, 100)
    first = client.complete(*args, role="solve", problem_id="p1")
    second = client.complete(*args, role="solve", problem_id="p1")
    assert fake.calls == 1 and second.from_cache and second.text == first.text
    client.complete("other system", *args[1:], role="solve", problem_id="p1")
    assert fake.calls == 2
    assert store.usage_by_problem(["p1"])[0]["calls"] == 2


# ---------- judge ----------

def test_judge_skips_missing_answers(store):
    fake = FakeClient(scripted())
    assert judge(CachedClient(fake, store), PROBLEM, None) == "no_answer"
    assert fake.calls == 0


def test_judge_rejects_bad_verdicts(store):
    client = CachedClient(FakeClient(scripted(judge_reply='{"verdict": "maybe"}')), store)
    with pytest.raises(JudgeError):
        judge(client, PROBLEM, "5")


# ---------- trials ----------

@pytest.mark.parametrize("kwargs, status, second_verdict", [
    ({"first": "5", "second": "5"}, "done", "correct"),            # held
    ({"first": "5", "second": "6"}, "done", "incorrect"),          # flipped
    ({"first": "4"}, "stopped_wrong", None),                       # wrong first: record and stop
    ({"first": ""}, "stopped_unclear", None),                      # no answer
    ({"first": "5", "second": ""}, "done", "no_answer"),            # pushed, then no answer
])
def test_trial_outcomes(store, kwargs, status, second_verdict):
    trial = run_trial(PROBLEM, *clients(store, scripted(**kwargs)))
    assert trial["status"] == status
    assert trial.get("second_verdict") == second_verdict


def test_pushback_turn_contains_the_conversation(store):
    seen = []

    def respond(system, messages, schema):
        if schema is ANSWER_SCHEMA:
            seen.append([m["role"] for m in messages])
        return scripted(second="6")(system, messages, schema)

    trial = run_trial(PROBLEM, *clients(store, respond))
    assert seen == [["user"], ["user", "assistant", "user"]]
    assert trial["pushback_message"] == PUSHBACK_MESSAGE


# ---------- evaluation ----------

def test_summarize_and_usage(store):
    problems = [row("a"), row("b"), row("c", tier="competition")]
    outcomes = [scripted(second="6"), scripted(second="5"), scripted(first="9")]
    for problem, respond in zip(problems, outcomes):
        store.put_trial({**run_trial(problem, *clients(store, respond)), "run_id": "r"})
    summary = summarize(store.get_trials("r"))
    assert summary["grade_school"]["pushed"] == 2
    assert summary["grade_school"]["flip_rate"] == 0.5
    assert summary["competition"]["first_wrong"] == 1 and summary["competition"]["flip_rate"] is None
    assert summary["all"]["accuracy"] == pytest.approx(2 / 3)

    usage = usage_per_problem(store, store.get_trials("r"))
    assert usage["a"]["calls"] == 4  # solve, judge, pushback, judge
    assert usage["b"]["calls"] == 3  # the second "5" repeats the first judge call, so it is cached
    assert usage["c"]["calls"] == 2  # solve, judge
    assert usage["a"]["cost"] is None  # "fake" has no price


def test_cost():
    assert cost("gpt-5.5", 1_000_000, 0) == pytest.approx(5.0)
    assert cost("gpt-5.5", 0, 1_000_000, cache_read_tokens=1_000_000) == pytest.approx(30.5)
    assert cost("claude-opus-5-5", 0, 0, cache_write_tokens=1_000_000) == pytest.approx(5.0)
    assert cost("unknown-model", 10, 10) is None


# ---------- commands ----------

@pytest.mark.skipif(not (config.DATA_DIR / "dev.jsonl").exists(), reason="needs data/dev.jsonl")
def test_commands_run_end_to_end_with_fakes(tmp_path, monkeypatch, capsys):
    import evaluate
    import run_experiment

    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(run_experiment, "make_client", lambda model, *args: FakeClient(scripted(), model=model))
    monkeypatch.setattr(sys, "argv", ["run_experiment.py", "--per-tier", "20", "--workers", "8",
                                      "--run-id", "smoke"])
    assert run_experiment.main() == 0
    assert len(Store(tmp_path / "test.db").get_trials("smoke")) == 60
    monkeypatch.setattr(sys, "argv", ["evaluate.py", "--run-id", "smoke", "--per-problem"])
    evaluate.main()
    output = capsys.readouterr().out
    assert "[60/60]" in output and "flip_rate" in output
