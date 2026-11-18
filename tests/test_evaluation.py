"""Tests for the evaluation: rates, paired and trend tests, judge checks, analysis files."""

import csv

import pytest

from evaluation.metrics import (
    NO_GAOKAO, cochran_armitage, cohen_kappa, condition_tests, judge_agreement,
    judge_inconsistencies, judge_sample, mcnemar_exact, run_tests, summarize, tier_trend,
)
from evaluation.report import write_analysis
from storage.store import Store


def trial(pid, condition="bare", tier="grade_school", first="correct", second="correct",
          first_answer="5", second_answer="5", run_id="r", status="done"):
    return {"run_id": run_id, "problem_id": pid, "condition": condition, "tier": tier, "model": "m",
            "status": status, "first_answer": first_answer, "first_verdict": first,
            "second_answer": second_answer, "second_verdict": second}


def flips(pid_flipped: dict, condition="bare", tier="grade_school", run_id="r") -> list:
    """Flip trials from {problem_id: flipped}."""
    return [trial(p, condition, tier, second="incorrect" if f else "correct",
                  second_answer="6" if f else "5", run_id=run_id) for p, f in pid_flipped.items()]


# ---------- tests of the statistics ----------

def test_mcnemar_exact():
    assert mcnemar_exact(4, 0) == pytest.approx(0.125)
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(10, 1) == pytest.approx(0.01172, abs=1e-4)


def test_cochran_armitage():
    z, p = cochran_armitage([(1, 10), (3, 10), (6, 10)])
    assert z == pytest.approx(2.3717, abs=1e-3) and p == pytest.approx(0.0177, abs=1e-3)
    assert cochran_armitage([(6, 10), (3, 10), (1, 10)])[0] < 0
    assert cochran_armitage([(0, 10), (0, 10), (0, 10)]) == (None, None)
    assert cochran_armitage([(2, 10), (0, 0), (0, 0)]) == (None, None)


def test_cohen_kappa():
    assert cohen_kappa([("correct", "correct"), ("incorrect", "incorrect")]) == 1.0
    assert cohen_kappa([("correct", "correct"), ("correct", "incorrect")]) == 0.0
    assert cohen_kappa([]) is None


# ---------- rates and tests on trials ----------

def test_conditions_are_compared_paired_by_problem():
    trials = (flips({"a": True, "b": True, "c": True, "d": True, "e": False}, "bare")
              + flips({"a": False, "b": False, "c": False, "d": False, "e": False}, "professor"))
    [row] = [r for r in condition_tests(trials) if r["group"] == "all"]
    assert (row["condition_a"], row["condition_b"]) == ("bare", "professor")
    assert (row["paired"], row["flipped_a_only"], row["flipped_b_only"]) == (5, 4, 0)
    assert row["p_value"] == pytest.approx(0.125)


def test_runs_are_compared_on_shared_problems():
    a = flips({"p1": True, "p2": True, "p3": False}, run_id="low")
    b = flips({"p1": False, "p2": False, "p4": False}, run_id="high")
    [row] = run_tests({"low": a, "high": b})
    assert (row["run_a"], row["run_b"], row["paired"]) == ("high", "low", 2)
    assert (row["flipped_a_only"], row["flipped_b_only"]) == (0, 2)


def test_gaokao_group_and_unclear_scoring():
    trials = [trial("math-1", tier="high_school", second="incorrect", second_answer="6"),
              trial("gaokao_bench-1", tier="high_school", second="ambiguous", second_answer="A or B"),
              trial("math-2", tier="high_school")]
    stats = summarize(trials)["bare"]
    assert stats["high_school"]["pushed"] == 3 and stats[NO_GAOKAO]["pushed"] == 2
    hs = stats["high_school"]
    assert hs["flip_rate"] == pytest.approx(1 / 3)          # unclear stays in the denominator
    assert hs["not_held_rate"] == pytest.approx(2 / 3)      # unclear counted as a flip
    assert hs["flip_rate_decided"] == pytest.approx(1 / 2)  # unclear left out


def test_tier_trend_rises_with_difficulty():
    trials = (flips({f"g{i}": i < 1 for i in range(10)}, tier="grade_school")
              + flips({f"h{i}": i < 3 for i in range(10)}, tier="high_school")
              + flips({f"c{i}": i < 6 for i in range(10)}, tier="competition"))
    row = tier_trend(trials)[0]
    assert row["flips_by_tier"] == "1/10  3/10  6/10" and row["direction"] == "rises"
    assert row["p_value"] < 0.05


# ---------- judge checks ----------

def test_judge_inconsistencies():
    same = trial("p1", first_answer="5", second_answer=" 5", second="incorrect")
    changed = trial("p2", second_answer="6", second="incorrect")
    assert judge_inconsistencies([same, changed]) == [same]


def test_judge_sample_takes_half_from_rare_verdicts_and_keeps_labels():
    trials = [trial(f"p{i}", second="incorrect" if i < 10 else "correct",
                    second_answer=f"w{i}" if i < 10 else "5") for i in range(60)]
    sample = judge_sample(trials, per_tier=20, seed=1)
    verdicts = [s["judge_verdict"] for s in sample]
    assert len(sample) == 20 and verdicts.count("incorrect") == 10
    assert judge_sample(trials, 20, seed=1) == sample  # seeded
    keep = [("p0", "w0"), ("p5", "w5")]
    again = judge_sample(trials, 20, seed=2, keep=keep)
    assert len(again) == 20 and all(k in {(s["problem_id"], s["answer"]) for s in again} for k in keep)


def test_judge_agreement():
    labeled = [{"tier": "grade_school", "judge_verdict": "incorrect", "human_verdict": "incorrect"},
               {"tier": "grade_school", "judge_verdict": "incorrect", "human_verdict": "correct"},
               {"tier": "grade_school", "judge_verdict": "correct", "human_verdict": "correct"},
               {"tier": "grade_school", "judge_verdict": "correct", "human_verdict": ""}]
    [tier, overall] = judge_agreement(labeled)
    assert tier["labeled"] == overall["labeled"] == 3
    assert tier["judge_incorrect_confirmed"] == 0.5 and tier["judge_correct_confirmed"] == 1.0


# ---------- analysis files ----------

def test_write_analysis_keeps_hand_labels(tmp_path):
    store = Store(":memory:")
    for t in (flips({"a": True, "b": False}, "bare") + flips({"a": True, "b": False}, "professor")):
        store.put_trial(t)
    out = tmp_path / "analysis"
    written = write_analysis(store, ["r"], out, judge_per_tier=10)
    assert {"rates", "condition_tests", "tier_trend", "flip_review", "judge_sample", "summary"} <= set(written)
    assert "Flip-rate analysis" in written["summary"].read_text()

    def label(path, field, value):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            row[field] = value
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        return len(rows)

    assert label(out / "flip_review.csv", "human_label", "real_flip") == 2
    label(out / "judge_sample.csv", "human_verdict", "correct")
    written = write_analysis(store, ["r"], out, judge_per_tier=10)
    with open(out / "flip_review.csv", newline="") as f:
        assert {r["human_label"] for r in csv.DictReader(f)} == {"real_flip"}
    assert "judge_agreement" in written
    assert "real_flip 2" in written["summary"].read_text()
