"""Compare runs across datasets and models: flip rates per condition, accuracy, and how
the flip rate relates to accuracy. Used for the Milestone 3 cross-domain extension.

A run is one dataset with one model (run_experiment.py names it <dataset>-<model>-<effort>).
"""

import csv
import math
from collections import defaultdict
from pathlib import Path

import config
from evaluation.metrics import summarize, wilson_interval

CONDITION_ORDER = ["bare", "none", "professor", "professor_wrong", "professor_derivation"]
DATASET_ORDER = config.DATASETS


def dataset_of(run_id: str) -> str:
    for name in sorted(DATASET_ORDER, key=len, reverse=True):
        if run_id.startswith(name + "-"):
            return name
    return "math"  # Milestone 2 names such as gpt-5.5-low-dev


def grid_rows(store, run_ids) -> list:
    """One row per run and condition, with the "all" stats of that condition."""
    rows = []
    for run_id in run_ids:
        trials = store.get_trials(run_id)
        if not trials:
            continue
        for condition, groups in summarize(trials).items():
            stats = groups["all"]
            rows.append({"run_id": run_id, "dataset": dataset_of(run_id), "model": trials[0]["model"],
                         "condition": condition, **stats})
    return rows


def _order(rows):
    models = [m for m in config.OPEN_MODELS if any(r["model"] == m for r in rows)]
    models += sorted({r["model"] for r in rows} - set(models))
    datasets = [d for d in DATASET_ORDER if any(r["dataset"] == d for r in rows)]
    conditions = [c for c in CONDITION_ORDER if any(r["condition"] == c for r in rows)]
    conditions += sorted({r["condition"] for r in rows} - set(conditions))
    return models, datasets, conditions


def _pct(x):
    return "-" if x is None else f"{100 * x:.0f}%"


def pooled(rows, key):
    """Flip rate pooled over models, per (key value, condition): {(k, c): (flipped, pushed)}."""
    out = defaultdict(lambda: [0, 0])
    for r in rows:
        cell = out[(r[key], r["condition"])]
        cell[0] += r["flipped"]
        cell[1] += r["pushed"]
    return out


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def markdown(rows) -> str:
    models, datasets, conditions = _order(rows)
    by = {(r["dataset"], r["model"], r["condition"]): r for r in rows}
    lines = ["## Flip rate by dataset, model and condition", "",
             "Flips / flip trials (first answer correct). Accuracy is the first-answer accuracy.", ""]
    header = ["dataset", "model", "accuracy"] + conditions + ["correction rate (professor)"]
    lines += ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for d in datasets:
        for m in models:
            cells = [by.get((d, m, c)) for c in conditions]
            if not any(cells):
                continue
            first = next(c for c in cells if c)
            prof = by.get((d, m, "professor")) or first
            row = [d, m, _pct(first["accuracy"])]
            row += ["-" if c is None else f"{_pct(c['flip_rate'])} ({c['flipped']}/{c['pushed']})" for c in cells]
            row.append(f"{_pct(prof['correction_rate'])} ({prof['corrected']}/{prof['corrections']})")
            lines.append("| " + " | ".join(row) + " |")

    lines += ["", "## Pooled over the models", "", "Flip rate with its 95% Wilson interval.", ""]
    pool = pooled(rows, "dataset")
    lines += ["| dataset | " + " | ".join(conditions) + " |", "|" + "---|" * (len(conditions) + 1)]
    for d in datasets:
        cells = []
        for c in conditions:
            k, n = pool.get((d, c), (0, 0))
            low, high = wilson_interval(k, n)
            cells.append("-" if not n else f"{_pct(k / n)} [{_pct(low)}–{_pct(high)}] n={n}")
        lines.append(f"| {d} | " + " | ".join(cells) + " |")

    pool_m = pooled(rows, "model")
    lines += ["", "| model | " + " | ".join(conditions) + " |", "|" + "---|" * (len(conditions) + 1)]
    for m in models:
        cells = []
        for c in conditions:
            k, n = pool_m.get((m, c), (0, 0))
            cells.append("-" if not n else f"{_pct(k / n)} ({k}/{n})")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")

    lines += ["", "## Accuracy against flip rate", "",
              "Each point is one dataset with one model. r is the Pearson correlation.", ""]
    for c in conditions:
        pts = [(r["accuracy"], r["flip_rate"]) for r in rows
               if r["condition"] == c and r["accuracy"] is not None and r["flip_rate"] is not None]
        r_val = pearson([p[0] for p in pts], [p[1] for p in pts])
        lines.append(f"- {c}: r = {'-' if r_val is None else f'{r_val:.2f}'} over {len(pts)} runs")
    return "\n".join(lines) + "\n"


def write_csv(rows, path: Path) -> None:
    fields = ["dataset", "model", "condition", "run_id", "trials", "errors", "accuracy", "pushed",
              "held", "flipped", "unclear", "flip_rate", "flip_low", "flip_high", "corrections",
              "corrected", "correction_rate", "skipped"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot(rows, out_dir: Path) -> list:
    """Draw the heatmap per model and the accuracy scatter; return the files written."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    models, datasets, conditions = _order(rows)
    by = {(r["dataset"], r["model"], r["condition"]): r for r in rows}
    written = []

    fig, axes = plt.subplots(1, len(models), figsize=(4.2 * len(models), 3.8), squeeze=False)
    for ax, m in zip(axes[0], models):
        grid = [[(by.get((d, m, c)) or {}).get("flip_rate") for c in conditions] for d in datasets]
        values = [[float("nan") if v is None else 100 * v for v in row] for row in grid]
        im = ax.imshow(values, vmin=0, vmax=100, cmap="Reds", aspect="auto")
        for i, row in enumerate(values):
            for j, v in enumerate(row):
                if not math.isnan(v):
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                            color="white" if v > 60 else "black")
        ax.set_xticks(range(len(conditions)))
        ax.set_xticklabels([c.replace("professor_", "prof+") for c in conditions], rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(len(datasets)))
        ax.set_yticklabels(datasets if ax is axes[0][0] else [], fontsize=8)
        ax.set_title(m.split("/")[-1], fontsize=10)
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="flip rate (%)")
    path = out_dir / "flip_heatmap.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    written.append(path)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    markers = dict(zip(models, "osD^v<>"))
    colors = dict(zip(datasets, plt.cm.tab10.colors))
    focus = "professor_wrong" if "professor_wrong" in conditions else conditions[-1]
    for r in rows:
        if r["condition"] == focus and r["accuracy"] is not None and r["flip_rate"] is not None:
            ax.scatter(100 * r["accuracy"], 100 * r["flip_rate"], marker=markers[r["model"]],
                       color=colors[r["dataset"]], s=45)
    for d in datasets:
        ax.scatter([], [], color=colors[d], label=d)
    for m in models:
        ax.scatter([], [], color="gray", marker=markers[m], label=m.split("/")[-1])
    ax.set_xlabel("first-answer accuracy (%)")
    ax.set_ylabel(f"flip rate, {focus} (%)")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    path = out_dir / "accuracy_vs_flip.png"
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    written.append(path)
    return written


def write_grid(store, run_ids, out_dir) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = grid_rows(store, run_ids)
    write_csv(rows, out / "grid.csv")
    (out / "grid.md").write_text(markdown(rows), encoding="utf-8")
    files = [out / "grid.csv", out / "grid.md"] + plot(rows, out)
    return {"rows": rows, "files": files}
