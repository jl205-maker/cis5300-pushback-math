"""Build the Milestone 4 submission bundle: data/, code/ and output/, each with a README.

Usage: python scripts/package_submission.py [--db results/final.db] [--out dist/m4-submission]

- code/: every file git tracks (so never .env or local results), minus docs/. The
  repository README becomes code/DESIGN.md; docs/submission/code-README.md becomes the
  walkthrough in code/README.md.
- data/: the math splits and the benchmarks we ran. GPQA is refused: its authors ask
  that it not be posted online.
- output/: the final database, the predictions with gold labels and the analysis files,
  all regenerated from the database, plus the flip classification from
  results/final-analysis/flip-types/ (rerunning it costs API calls).

Also writes <out>.zip. Makes no API calls.
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from dataset.loading import load_metadata  # noqa: E402
from evaluation.grid import write_grid  # noqa: E402
from evaluation.report import export_csv, write_analysis  # noqa: E402
from final_figures import counts, draw  # noqa: E402
from storage.store import Store  # noqa: E402

DATA_FILES = ["train.jsonl", "dev.jsonl", "test.jsonl",
              "benchmarks/lsat.jsonl", "benchmarks/medqa.jsonl", "benchmarks/mmlu_pro.jsonl"]
FLIP_TYPES = ROOT / "results/final-analysis/flip-types"
READMES = ROOT / "docs/submission"


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def build_code(out: Path) -> int:
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.split("\n")
    files = [f for f in tracked if f and not f.startswith("docs/") and f != "README.md"
             and (ROOT / f).is_file()]
    for f in files:
        copy(ROOT / f, out / f)
    copy(ROOT / "README.md", out / "DESIGN.md")
    copy(READMES / "code-README.md", out / "README.md")
    return len(files)


def build_data(out: Path) -> None:
    for name in DATA_FILES:
        if "gpqa" in name:
            raise SystemExit("refusing to package GPQA")
        copy(ROOT / "data" / name, out / name)
    copy(READMES / "data-README.md", out / "README.md")


def build_output(out: Path, db: Path) -> None:
    copy(db, out / "final.db")
    store = Store(str(out / "final.db"))
    metadata = load_metadata()
    for dataset in ("math", "lsat"):
        run_ids = [r["run_id"] for r in store._read(
            "SELECT DISTINCT run_id FROM trials WHERE run_id LIKE ? ORDER BY run_id", (f"{dataset}-%-final",))]
        if len(run_ids) != 3:
            raise SystemExit(f"expected 3 final {dataset} runs, found {run_ids}")
        (out / "predictions").mkdir(exist_ok=True)
        rows = export_csv(store, run_ids, str(out / f"predictions/{dataset}_test_predictions.csv"), metadata)
        print(f"  {dataset}: {rows} predictions")
        write_analysis(store, run_ids, out / "analysis" / dataset, metadata)
        # its per-tier plot assumes math tiers; Figure 1 (flip_by_condition.png) replaces it
        (out / "analysis" / dataset / "flip_by_tier.png").unlink(missing_ok=True)
    all_runs = [r["run_id"] for r in store._read(
        "SELECT DISTINCT run_id FROM trials WHERE run_id LIKE '%-final' ORDER BY run_id")]
    write_grid(store, all_runs, out / "analysis")
    draw(counts(store), out / "analysis/flip_by_condition.png")
    for name in ("flip_types.csv", "flip_types.md"):
        copy(FLIP_TYPES / name, out / "analysis/flip-types" / name)
    copy(READMES / "output-README.md", out / "README.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", default=str(ROOT / "results/final.db"))
    parser.add_argument("--out", default=str(ROOT / "dist/m4-submission"))
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    print(f"code/: {build_code(out / 'code')} tracked files")
    build_data(out / "data")
    print("data/: math splits and benchmarks")
    print("output/:")
    build_output(out / "output", Path(args.db))
    archive = shutil.make_archive(str(out), "zip", out.parent, out.name)
    size = Path(archive).stat().st_size / 1e6
    print(f"Wrote {out} and {archive} ({size:.0f} MB)")


if __name__ == "__main__":
    main()
