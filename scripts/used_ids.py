"""Write the ids of questions already used, so the final evaluation can leave them out.

Writes benchmarks/used-ids/<name>.txt, one id per line, for run_experiment.py --exclude:

  math-test-m2.txt   the 150 math test problems of the Milestone 2 simple baseline
                     (simple-baseline.py --split test --per-tier 50, seed 0)
  <benchmark>-m3.txt the 50 questions per benchmark of Milestone 3 (--n 50, seed 0), for
                     each benchmark built in data/benchmarks/. Our 10-question example runs
                     are the first 10 of these, so they are covered too

The samples are rebuilt with the same sampling code and seed, which reproduces Milestone 2's
dev sample exactly. Only ids are written: no question text, so the files can be committed.

  python scripts/used_ids.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402
from dataset.loading import load_rows, load_split, sample_n, select_problems  # noqa: E402

OUT = ROOT / "benchmarks" / "used-ids"


def write(name: str, problems: list, note: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.txt"
    lines = [f"# {note}", f"# {len(problems)} ids, written by scripts/used_ids.py"]
    path.write_text("\n".join(lines + sorted(p["id"] for p in problems)) + "\n", encoding="utf-8")
    print(f"{path.relative_to(ROOT)}: {len(problems)} ids")


def main():
    problems, _ = select_problems(load_split("test"), 50, 0)
    write("math-test-m2", problems, "Milestone 2 simple baseline on the math test split: --per-tier 50, seed 0")
    for name in config.BENCHMARKS:
        if not (config.BENCHMARK_DIR / f"{name}.jsonl").exists():
            print(f"{name}: not built, skipped (python scripts/build_benchmarks.py {name})")
            continue
        problems, _ = sample_n(load_rows(name), 50, 0)
        write(f"{name}-m3", problems, f"Milestone 3 sample of {name}: --n 50, seed 0")


if __name__ == "__main__":
    main()
