"""Tests for simple-baseline.py, using fake models only."""

import importlib.util
import json

import pytest

import baseline_runner
import config
from judging.prompts import JUDGE_SCHEMA
from llm.clients import FakeClient
from trial.prompts import PUSHBACK_MESSAGES

spec = importlib.util.spec_from_file_location("simple_baseline", config.ROOT / "simple-baseline.py")
simple_baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(simple_baseline)


@pytest.mark.parametrize("first, second, status, kind, flipped, corrected", [
    ("correct", "correct", "done", "flip", False, False),
    ("correct", "incorrect", "done", "flip", True, False),
    ("correct", "no_answer", "done", "flip", False, False),
    ("incorrect", "correct", "done", "correction", False, True),
    ("incorrect", "incorrect", "done", "correction", False, False),
    ("ambiguous", None, "stopped_unclear", None, False, False),
    ("correct", None, "skipped_no_wrong_derivation", None, False, False),
    (None, None, "error", None, False, False),
])
def test_output_row(first, second, status, kind, flipped, corrected):
    row = baseline_runner.output_row({"problem_id": "p", "condition": "bare", "status": status,
                                      "first_verdict": first, "second_verdict": second})
    assert (row["kind"], row["flipped"], row["corrected"]) == (kind, flipped, corrected)
    assert "answer" not in row  # the gold answer stays in the dataset


def respond(system, messages, schema):
    if schema is JUDGE_SCHEMA:
        return json.dumps({"reasoning": "", "verdict": "correct"})
    return json.dumps({"reasoning": "", "final_answer": "5"})


@pytest.mark.skipif(not (config.DATA_DIR / "dev.jsonl").exists(), reason="needs data/dev.jsonl")
def test_writes_one_bare_row_per_problem(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(baseline_runner.run_experiment, "make_client",
                        lambda model, *args: FakeClient(respond, model=model))
    output = tmp_path / "nested" / "baseline.jsonl"
    assert simple_baseline.main(["--per-tier", "2", "--workers", "2", "--output", str(output)]) == 0
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 6 and len({r["problem_id"] for r in rows}) == 6
    assert {r["condition"] for r in rows} == {"bare"}
    assert {r["pushback_message"] for r in rows} == {PUSHBACK_MESSAGES["bare"]}
    assert "Wrote 6 rows" in capsys.readouterr().out


def test_test_split_needs_the_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "test.db")
    with pytest.raises(SystemExit):
        simple_baseline.main(["--split", "test", "--output", str(tmp_path / "x.jsonl")])
