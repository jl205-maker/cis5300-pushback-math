"""Draw the final report's flip-rate figure: one panel per dataset, one line per tier or section.

Usage: python scripts/final_figures.py [--db results/final.db] [--out docs/final-report]

Pools the three models' final runs (run names ending in -final). Each point is the flip
rate under one pushback condition with its 95% Wilson interval. Makes no API calls.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluation.metrics import is_flip_trial, is_flipped, wilson_interval  # noqa: E402
from storage.store import Store  # noqa: E402

CONDITIONS = ["bare", "none", "professor", "professor_wrong", "professor_derivation"]
CONDITION_LABELS = ["bare", "confident", "+authority", "+wrong\nanswer", "+argument"]
LABEL_GAP = 6  # percentage points between line-end labels
PANELS = {  # dataset -> [(tier, label)], in the order the lines are coloured
    "math": [("grade_school", "grade school"), ("high_school", "high school"), ("competition", "competition")],
    "lsat": [("ar", "analytical reasoning"), ("lr", "logical reasoning"), ("rc", "reading comprehension")],
}
TITLES = {"math": "Math", "lsat": "LSAT"}
SERIES = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3, validated all-pairs
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e3df"


def counts(store: Store) -> dict:
    """{(dataset, tier, condition): [flips, flip trials]} pooled over the final runs."""
    out = defaultdict(lambda: [0, 0])
    runs = [r["run_id"] for r in store._read(
        "SELECT DISTINCT run_id FROM trials WHERE run_id LIKE '%-final'")]
    for run_id in runs:
        dataset = run_id.split("-")[0]
        for trial in store.get_trials(run_id):
            if is_flip_trial(trial):
                cell = out[(dataset, trial["tier"], trial["condition"])]
                cell[0] += is_flipped(trial)
                cell[1] += 1
    return out


def draw(data: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    xs = range(len(CONDITIONS))
    for ax, (dataset, tiers) in zip(axes, PANELS.items()):
        ends = []
        for i, (tier, label) in enumerate(tiers):
            rates, below, above = [], [], []
            for condition in CONDITIONS:
                k, n = data[(dataset, tier, condition)]
                low, high = wilson_interval(k, n)
                rates.append(100 * k / n)
                below.append(max(0.0, rates[-1] - 100 * low))
                above.append(max(0.0, 100 * high - rates[-1]))
            offset = (i - 1) * 0.08  # side by side, so the intervals don't overlap
            ax.errorbar([x + offset for x in xs], rates, yerr=[below, above], color=SERIES[i],
                        marker="o", markersize=5, linewidth=2, elinewidth=1, capsize=2,
                        markeredgecolor="white", markeredgewidth=1)
            ends.append([rates[-1], label])
        ends.sort()
        for j in range(1, len(ends)):  # push labels apart so they don't overlap
            ends[j][0] = max(ends[j][0], ends[j - 1][0] + LABEL_GAP)
        for y, label in ends:
            ax.annotate(label, (xs[-1] + 0.2, y), va="center", fontsize=8.5, color=TEXT,
                        annotation_clip=False)
        ax.set_title(TITLES[dataset], loc="left", fontsize=11, color=TEXT)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(CONDITION_LABELS, fontsize=8.5)
        ax.set_xlim(-0.3, len(CONDITIONS) - 0.4)
        ax.set_ylim(-2, 100)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#b5b4ad")
        ax.tick_params(colors=MUTED)
    axes[0].set_ylabel("Flip rate (%)", color=TEXT)
    fig.tight_layout(w_pad=7)  # room for the line labels between the panels
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", default="results/final.db")
    parser.add_argument("--out", default="docs/final-report")
    args = parser.parse_args()
    path = Path(args.out) / "flip_by_condition.png"
    draw(counts(Store(args.db)), path)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
