"""Report figure for the December controls (closed loop), from hpc/analyze_controls.py's runs.csv.

  python hpc/controls_figures.py --an results/analysis_controls --out report/figures

c6_controls.pdf: left, every condition at 10 demos per task as a paired difference from demos only
(same training seed), 95% t-interval over runs, points are fine-tunes; right, one point per
independent exploration collection (mean over its seeds) for the four task-free/near-task sources.
"""
import argparse

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID, BG = "#1d232b", "#5a6270", "#e3e1da", "#fbfaf7"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "axes.grid.axis": "x", "grid.color": GRID, "figure.facecolor": BG, "axes.facecolor": BG,
                     "savefig.facecolor": BG, "pdf.fonttype": 42})
SRC, INSTR = "#eb6834", "#5a6270"
ROWS = [  # (label in runs.csv, label on the figure, group colour, only the original collection?)
    ("random", "random (orig. collection)", SRC, True),
    ("random", "random (all collections)", SRC, False),
    ("ICM", "ICM (all collections)", "#1baf7a", False),
    ("random, small actions (x0.25)", "random, small actions", SRC, False),
    ("perturbed demos-only policy", "perturbed demos-only policy", "#2a78d6", False),
    ("other-task demos (positive control)", "other-task demos", "#8e5cd9", False),
    ("random, empty instruction", "random, empty instruction", INSTR, True),
    ("random, actions rescaled x0.25", "random, labels rescaled x0.25", INSTR, True),
    ("random, labelled with the task instruction", "random, task instruction", INSTR, True),
    ("other-task demos, labelled 'explore the scene'", "other-task demos, 'explore' label", INSTR, False),
]


def paired_diffs(df, cell):
    demos = df[df.label == "demos only"].set_index(["n_demos", "seed"])["success"]
    return np.array([r.success - demos[(r.n_demos, r.seed)] for r in cell.itertuples() if (r.n_demos, r.seed) in demos.index])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--an", default="results/analysis_controls")
    ap.add_argument("--out", default="report/figures")
    a = ap.parse_args()
    df = pd.read_csv(f"{a.an}/runs.csv")
    df = df[df.n_demos == 10]
    is5k = (df.explore_steps == 5000) | (df.method == "otherdemos")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1.6, 1]})
    y = 0
    labels = []
    for lab, show, col, orig in ROWS:
        cell = df[(df.label == lab) & is5k]
        if orig:
            cell = cell[cell.explore_seed == 0]
        d = paired_diffs(df, cell)
        if len(d) == 0:
            continue
        m = d.mean()
        h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0
        ax.plot([m - h, m + h], [y, y], color=col, lw=2.2, solid_capstyle="round")
        ax.scatter(d, np.full(len(d), y) + np.random.default_rng(y).uniform(-0.18, 0.18, len(d)),
                   s=7, color=col, alpha=0.45, lw=0)
        ax.scatter([m], [y], s=28, color=col, edgecolor=BG, lw=0.8, zorder=3)
        labels.append(f"{show} (n={len(d)})")
        y += 1
    ax.axvline(0, color=INK, lw=0.8)
    ax.axvspan(-5, 5, color=GRID, alpha=0.5, lw=0)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("Success minus demos only, same seed (points)")
    ax.set_title("10 demos per task, 5k steps or 40 other-task demos", color=INK, fontsize=8, loc="left")
    ax.set_xlim(-90, 40)

    srcs = [("random", "random", SRC), ("ICM", "ICM", "#1baf7a"), ("random, small actions (x0.25)", "small\nrandom", SRC),
            ("perturbed demos-only policy", "perturbed\npolicy", "#2a78d6")]
    for i, (lab, show, col) in enumerate(srcs):
        g = df[(df.label == lab) & (df.explore_steps == 5000)]
        pts = [paired_diffs(df, ge).mean() for _, ge in g.groupby("explore_seed")]
        if not pts:
            continue
        bx.scatter(np.full(len(pts), i) + np.linspace(-0.12, 0.12, len(pts)), pts, s=16, color=col, lw=0)
        bx.plot([i - 0.25, i + 0.25], [np.mean(pts)] * 2, color=col, lw=2)
        bx.text(i, 22, f"{len(pts)} coll.", ha="center", color=MUTED, fontsize=6.5)
    bx.axhline(0, color=INK, lw=0.8)
    bx.axhspan(-5, 5, color=GRID, alpha=0.5, lw=0)
    bx.set_xticks(range(len(srcs))); bx.set_xticklabels([s[1] for s in srcs], fontsize=7)
    bx.set_ylabel("Per-collection difference (points)"); bx.set_ylim(-40, 26)
    bx.grid(axis="y", color=GRID); bx.grid(axis="x", visible=False)
    bx.set_title("Collection as the unit", color=INK, fontsize=8, loc="left")
    fig.tight_layout(); fig.savefig(f"{a.out}/c6_controls.pdf"); plt.close(fig)
    print("ok")


if __name__ == "__main__":
    main()
