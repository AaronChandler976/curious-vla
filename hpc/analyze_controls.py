"""Statistics for the December controls, scored closed loop (eval_nas10).

Reads every run under one or more runs directories (the cluster's runs/ and the desktop's) and writes:
  runs.csv         one row per run used here (controls, their baselines, all exploration collections)
  controls.csv     each control cell vs demos only at the same demo budget, paired by training seed;
                   prompt and action-scale variants also vs plain random (same collection and seeds)
  collections.csv  random and ICM at 5k steps / 10 demos per task with the exploration collection as
                   the unit: one paired difference vs demos only per collection
  summary.md       the same, as tables, plus the ICM-vs-random contrast over collections with a TOST
                   equivalence test at +-5 points

Controls (run name pieces): otherdemos = real demos of the suite's other tasks in place of exploration
data (positive control); pnoise = perturbed demos-only policy; rsmall = random with small actions;
_vnoprompt / _vtaskprompt / _vexplprompt = exploration instruction relabelled; _vascale = exploration
actions' arm dims x0.25.

  python hpc/analyze_controls.py runs ~/cvla-desk/runs --out results/analysis_controls
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

NAME = re.compile(r"^(?P<cond>demos|mix-(?P<method>\w+?)-(?P<steps>\d+))_(?P<suite>\w+?)_tasks(?P<tasks>[\d-]+)"
                  r"_n(?P<n>\d+)_s(?P<seed>\d+)(?:_e(?P<eseed>\d+))?(?:_f(?P<pct>\d+))?(?:_t(?P<tsteps>\d+))?"
                  r"(?:_v(?P<var>\w+))?$")
LABEL = {("otherdemos", None): "other-task demos (positive control)",
         ("otherdemos", "explprompt"): "other-task demos, labelled 'explore the scene'",
         ("pnoise", None): "perturbed demos-only policy",
         ("rsmall", None): "random, small actions (x0.25)",
         ("random", "noprompt"): "random, empty instruction",
         ("random", "taskprompt"): "random, labelled with the task instruction",
         ("random", "ascale"): "random, actions rescaled x0.25",
         ("random", None): "random",
         ("icm", None): "ICM"}
N_BOOT = 10000
EQ = 5.0   # equivalence margin, points


def load(dirs: list[Path]) -> pd.DataFrame:
    rows, seen = [], set()
    for d in dirs:
        for p in sorted(d.glob("*/eval_nas10/eval_info.json")):
            name = p.parent.parent.name
            m = NAME.match(name)
            if not m or name in seen:
                continue
            if m["tsteps"] or m["pct"]:
                continue   # 10k-step and mixing-ratio runs are analysed elsewhere
            seen.add(name)
            o = json.loads(p.read_text())["overall"]
            rows.append({"run": name, "method": m["method"] or "demos", "variant": m["var"],
                         "explore_steps": int(m["steps"] or 0), "n_demos": int(m["n"]), "seed": int(m["seed"]),
                         "explore_seed": int(m["eseed"] or 0), "success": 100 * o["n_success"] / o["n_episodes"],
                         "source_dir": str(d)})
    df = pd.DataFrame(rows)
    var = [v if isinstance(v, str) else None for v in df.variant]
    df["label"] = [LABEL.get((m, v), f"{m} {v or ''}".strip()) if m != "demos" else "demos only"
                   for m, v in zip(df.method, var)]
    return df


def ci_t(x: np.ndarray) -> tuple[float, float]:
    if len(x) < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return (x.mean() - h, x.mean() + h)


def boot_ci(x: np.ndarray, rng) -> tuple[float, float]:
    if len(x) < 2:
        return (np.nan, np.nan)
    b = rng.choice(x, (N_BOOT, len(x))).mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def paired(df: pd.DataFrame, cell: pd.DataFrame, base: pd.DataFrame) -> np.ndarray:
    """Per-run differences, cell run minus the base run with the same training seed (and budget)."""
    b = base.set_index(["n_demos", "seed"])["success"]
    return np.array([r.success - b[(r.n_demos, r.seed)] for r in cell.itertuples() if (r.n_demos, r.seed) in b.index])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rng = np.random.default_rng(0)
    df = load(args.runs)
    demos = df[df.method == "demos"]
    keep = (df.method != "demos") & ~((df.method.isin(["random", "icm", "icmw"])) & df.variant.isna()
                                      & (df.explore_steps != 5000))
    used = pd.concat([demos, df[keep & (df.method != "icmw")]])
    args.out.mkdir(parents=True, exist_ok=True)
    used.sort_values(["label", "n_demos", "explore_seed", "seed"]).to_csv(args.out / "runs.csv", index=False)

    # --- controls vs demos only (paired by seed), variants also vs plain random on the same collection
    rows = []
    controls = df[(df.method.isin(["otherdemos", "pnoise", "rsmall"])) | df.variant.notna()]
    plain_random = df[(df.method == "random") & df.variant.isna() & (df.explore_steps == 5000) & (df.explore_seed == 0)]
    for (label, n), cell in controls.groupby(["label", "n_demos"]):
        d = paired(df, cell, demos)
        row = {"condition": label, "n_demos": n, "runs": len(cell), "collections": cell.explore_seed.nunique(),
               "mean": round(cell.success.mean(), 1), "std": round(cell.success.std(ddof=1), 1) if len(cell) > 1 else np.nan,
               "demos_mean_same_seeds": round(cell.success.mean() - d.mean(), 1) if len(d) else np.nan,
               "diff_vs_demos": round(d.mean(), 1) if len(d) else np.nan}
        lo, hi = ci_t(d); row["ci95_t"] = f"{lo:+.1f} to {hi:+.1f}" if len(d) > 1 else ""
        lo, hi = boot_ci(d, rng); row["ci95_boot"] = f"{lo:+.1f} to {hi:+.1f}" if len(d) > 1 else ""
        row["p_paired_t"] = round(stats.ttest_1samp(d, 0).pvalue, 3) if len(d) > 1 else np.nan
        if cell.variant.notna().all() and cell.method.iloc[0] == "random":
            r = paired(df, cell, plain_random[plain_random.n_demos == n])
            row["diff_vs_plain_random"] = round(r.mean(), 1) if len(r) else np.nan
            lo, hi = ci_t(r); row["ci95_vs_random"] = f"{lo:+.1f} to {hi:+.1f}" if len(r) > 1 else ""
        rows.append(row)
    ctrl = pd.DataFrame(rows)
    ctrl.to_csv(args.out / "controls.csv", index=False)

    # --- the exploration collection as the unit (5k steps, 10 demos/task)
    coll_rows = []
    for m in ("random", "icm", "pnoise", "rsmall"):
        g = df[(df.method == m) & df.variant.isna() & (df.explore_steps == 5000) & (df.n_demos == 10)]
        for e, ge in g.groupby("explore_seed"):
            d = paired(df, ge, demos)
            coll_rows.append({"source": m, "collection": e, "runs": len(ge), "mean": round(ge.success.mean(), 1),
                              "diff_vs_demos": round(d.mean(), 1)})
    coll = pd.DataFrame(coll_rows)
    coll.to_csv(args.out / "collections.csv", index=False)

    lines = ["# December controls (closed loop, n_action_steps 10)", "",
             "Success over 100 episodes per run (50 per task). Differences are paired by training seed against "
             "demos only at the same demo budget (demos-only seeds 0-9 exist for every budget). CIs are 95%.", "",
             "## Controls vs demos only", "",
             "| condition | demos/task | runs | collections | mean % | demos only (same seeds) | diff | 95% CI (t) | 95% CI (bootstrap) | p | diff vs plain random | 95% CI |",
             "|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|"]
    for r in ctrl.sort_values(["n_demos", "condition"]).itertuples():
        vr = getattr(r, "diff_vs_plain_random", np.nan)
        lines.append(f"| {r.condition} | {r.n_demos} | {r.runs} | {r.collections} | {r.mean} | {r.demos_mean_same_seeds} | "
                     f"{r.diff_vs_demos:+.1f} | {r.ci95_t} | {r.ci95_boot} | {r.p_paired_t} | "
                     f"{'' if pd.isna(vr) else f'{vr:+.1f}'} | {getattr(r, 'ci95_vs_random', '') if not pd.isna(vr) else ''} |")
    lines += ["", "## Exploration collection as the unit (5k steps, 10 demos/task)", "",
              "One paired difference vs demos only per collection (mean over its training seeds).", "",
              "| source | collections | mean diff vs demos | 95% CI (t over collections) | collections below demos | per-collection diffs |",
              "|---|---:|---:|---|---:|---|"]
    per = {}
    for m, g in coll.groupby("source"):
        x = g.diff_vs_demos.to_numpy(); per[m] = x
        lo, hi = ci_t(x)
        lines.append(f"| {LABEL.get((m, None), m)} | {len(x)} | {x.mean():+.1f} | "
                     f"{'' if len(x) < 2 else f'{lo:+.1f} to {hi:+.1f}'} | {(x < 0).sum()} of {len(x)} | "
                     f"{' '.join(f'{v:+.0f}' for v in x)} |")
    for a, b in (("icm", "random"), ("pnoise", "random"), ("rsmall", "random")):
        if a in per and b in per and len(per[a]) > 1 and len(per[b]) > 1:
            x, y = per[a], per[b]
            diff = x.mean() - y.mean()
            se = np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
            dof = se ** 4 / ((x.var(ddof=1) / len(x)) ** 2 / (len(x) - 1) + (y.var(ddof=1) / len(y)) ** 2 / (len(y) - 1))
            h = stats.t.ppf(0.975, dof) * se
            p_tost = max(stats.t.sf((diff + EQ) / se, dof), stats.t.sf((EQ - diff) / se, dof))
            lines.append("")
            lines.append(f"**{LABEL.get((a, None), a)} vs {LABEL.get((b, None), b)}** over collections "
                         f"({len(x)} vs {len(y)}): {diff:+.1f} points, 95% CI {diff - h:+.1f} to {diff + h:+.1f} "
                         f"(Welch p = {stats.ttest_ind(x, y, equal_var=False).pvalue:.3f}); "
                         f"equivalence within +-{EQ:.0f} points: TOST p = {p_tost:.3f} "
                         f"({'equivalent' if p_tost < 0.05 else 'not shown'}).")
    (args.out / "summary.md").write_text("\n".join(lines) + "\n")

    # LaTeX rows for the report's controls table (10 demos per task), every number from the runs.
    def tex_row(name, cell):
        d = paired(df, cell, demos)
        lo, hi = ci_t(d)
        fmt = lambda v: f"${v:+.1f}$".replace("+-", "-")
        return (f"{name} & {len(cell)} & {cell.success.mean():.1f} & {fmt(d.mean())} "
                f"[{fmt(lo)}, {fmt(hi)}] \\\\")
    t = df[df.n_demos == 10]
    src = lambda m: t[(t.method == m) & t.variant.isna() & (t.explore_steps.isin([5000, 5]))]
    var = lambda m, v: t[(t.method == m) & (t.variant == v)]
    tex = [tex_row(f"random, {src('random').explore_seed.nunique()} collections", src("random")),
           tex_row(f"ICM, {src('icm').explore_seed.nunique()} collections", src("icm")),
           tex_row("random, small actions", src("rsmall")),
           tex_row("perturbed demos-only policy", src("pnoise")),
           tex_row("other-task demos", src("otherdemos")),
           "\\midrule",
           tex_row("random, empty instruction", var("random", "noprompt")),
           tex_row("random, labels $\\times0.25$", var("random", "ascale")),
           tex_row("random, task instruction", var("random", "taskprompt")),
           tex_row("other-task demos, ``explore'' label", var("otherdemos", "explprompt"))]
    (args.out / "controls_table.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
