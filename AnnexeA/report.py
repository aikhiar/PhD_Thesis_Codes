"""
report.py -- the figures, tables and quoted values of Appendix A ("Summary of
Computational Results"), built from the results of a run of the protocol.

    python report.py
        from thesis_results/ (the run reported in the thesis) -> report/
    python report.py --results results --out results/report
        from a new run of experiment.py

Inputs (the files written by experiment.py, same format in thesis_results/):
    exact.csv     per instance: n, m, T, Gurobi peak load, time, status (1 optimal, 0 time limit)
    runs.csv.gz   per method, instance and run: peak load, optimality gap (%), execution time (s)
    bounds.csv    per method and instance: LLL-Hoeffding (ULH) and LLL-Bernstein (ULB) bounds,
                  best peak load found f_star

Outputs (folder --out):
    appA_gap_leading.pdf   Figure (a): mean optimality gap of HSR, RR, HSG, GH (+/- 1 std, truncated at 0)
    appA_gap_trailing.pdf  Figure (b): SA, LPR, HSL, with HSR for reference
    appA_time.pdf          Figure (c): mean execution time (log scale)
    appA_bounds.pdf        Figure (d): bound / best peak load
    table_summary.csv      Table "Mean optimality gap and mean execution time ... average rank", Friedman test
    table_wilcoxon.csv     Table "Holm-adjusted p-values of the pairwise Wilcoxon signed-rank tests"
    numbers.txt            every other value quoted in the text of the section

Statistics (as in the thesis):
    per-instance values are the means over the 100 runs;
    mean gap of a method = mean over the 40 instances of its per-instance mean gaps rounded to
    2 decimals; mean time = mean of the per-instance mean times;
    Friedman test and average ranks (rank 1 = lowest mean gap) on the per-instance mean gaps;
    pairwise Wilcoxon signed-rank tests (scipy defaults) on the per-instance mean gaps rounded to
    2 decimals, Holm step-down correction over the 21 pairs, alpha = 0.05.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, MultipleLocator  # noqa: E402
from scipy.stats import friedmanchisquare, rankdata, wilcoxon  # noqa: E402

HERE = Path(__file__).resolve().parent

# method short names, in the order of the protocol
METHODS = ["GH", "RR", "LPR", "SA", "HSG", "HSR", "HSL"]
NAMES = {"GH": "Greedy Heuristic", "RR": "Randomized Resampling", "LPR": "LP-Based Rounding",
         "SA": "Simulated Annealing", "HSG": "Hybrid SA-Greedy", "HSR": "Hybrid SA-Resampling",
         "HSL": "Hybrid SA-LP"}
COLORS = {"HSR": "#0072B2", "RR": "#009E73", "HSG": "#E69F00", "GH": "#CC79A7",
          "SA": "#D55E00", "LPR": "#56B4E9", "HSL": "#666666"}
MARKERS = {"HSR": "o", "RR": "s", "HSG": "^", "GH": "D", "SA": "v", "LPR": "+", "HSL": "x"}
LEADING = ["HSR", "RR", "HSG", "GH"]
TRAILING = ["SA", "LPR", "HSL"]
ALPHA = 0.05
ZERO_TIME = 5e-5          # where a time recorded as 0 (4-decimal resolution) is drawn
INSTANCES_PER_SIZE = 5


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------

def load(results: Path):
    rd = dict(float_precision="round_trip")
    exact = pd.read_csv(results / "exact.csv", **rd).sort_values("instance_id").reset_index(drop=True)
    runs = pd.read_csv(results / "runs.csv.gz", **rd)
    bounds = pd.read_csv(results / "bounds.csv", **rd)
    return exact, runs, bounds


def per_instance(runs: pd.DataFrame, column: str, how: str = "mean", ddof: int = 1) -> dict:
    """method -> array over the instances of the mean (or std) over the runs."""
    out = {}
    for m in METHODS:
        g = runs[runs.method == m].groupby("instance_id")[column]
        out[m] = (g.mean() if how == "mean" else g.std(ddof=ddof)).sort_index().to_numpy()
    return out


def holm(pvalues: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvalues, dtype=float)
    k = len(p)
    order = np.argsort(p)
    adj = np.empty(k)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (k - rank) * p[idx]))
        adj[idx] = running
    return adj


def fmt_p(p: float) -> str:
    s = f"{p:.2e}" if p < 0.01 else f"{p:.3f}"
    return s + ("*" if p < ALPHA else "")


def fmt_time(t: float) -> str:
    return f"{t:.3f}" if t >= 1e-3 else f"{t:.4f}"


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------

def style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 9,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.3,
        "lines.markersize": 2.8,
    })


def size_axis(ax, sizes: list) -> None:
    """Instances 1..40 on x, dotted separators between the fleet sizes, labelled at the top."""
    n_inst = len(sizes) * INSTANCES_PER_SIZE
    ax.set_xlim(0.4, n_inst + 0.6)
    ax.xaxis.set_major_locator(FixedLocator([1] + list(range(5, n_inst + 1, 5))))
    ax.xaxis.set_minor_locator(FixedLocator(list(range(1, n_inst + 1))))
    ax.set_xlabel("Instance")
    for k in range(1, len(sizes)):
        ax.axvline(k * INSTANCES_PER_SIZE + 0.5, color="#777777", lw=0.8, ls=(0, (2, 2)), zorder=1)
    for k, n in enumerate(sizes):
        label = f"$n={n}$" if k == 0 else f"{n}"
        ax.text(k * INSTANCES_PER_SIZE + 3.0, 0.985, label, transform=ax.get_xaxis_transform(),
                ha="center", va="top", color="#555555", fontsize=8)


def legend_top(ax, ncol: int) -> None:
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=ncol, frameon=False,
              handlelength=1.8, columnspacing=1.0, handletextpad=0.5, borderaxespad=0.2)


def save(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_gap(path: Path, x, gap_mean, gap_std, methods, sizes, top, reference=None) -> None:
    fig, ax = plt.subplots(figsize=(3.2, 2.55))
    for m in methods:
        mu, sd = gap_mean[m], gap_std[m]
        ax.fill_between(x, np.maximum(mu - sd, 0.0), mu + sd, color=COLORS[m], alpha=0.15, lw=0, zorder=2)
        ax.plot(x, mu, color=COLORS[m], marker=MARKERS[m], label=m, zorder=3)
    if reference is not None:
        ax.plot(x, gap_mean[reference], color=COLORS[reference], ls="--", lw=1.3,
                label=f"{reference} (reference)", zorder=3)
    ax.set_ylim(0, top)
    ax.set_ylabel("Optimality gap (%)")
    size_axis(ax, sizes)
    legend_top(ax, ncol=4)
    save(fig, path)


def fig_time(path: Path, x, time_mean, sizes) -> None:
    fig, ax = plt.subplots(figsize=(3.2, 2.7))
    for m in LEADING + TRAILING:
        t = np.round(time_mean[m], 4)            # 4-decimal resolution of the recorded times
        t = np.where(t <= 0.0, ZERO_TIME, t)
        ax.plot(x, t, color=COLORS[m], marker=MARKERS[m], label=m, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(top=10 ** (np.log10(max(time_mean[m].max() for m in time_mean)) + 0.5))
    ax.set_ylabel("Execution time (s)")
    size_axis(ax, sizes)
    legend_top(ax, ncol=4)
    save(fig, path)


def fig_bounds(path: Path, x, ratio_h, ratio_b, ratio_b_lpr, sizes) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.55))
    for (mu, sd), color, marker, label in (
            (ratio_h, COLORS["HSG"], "^", "LLL-Hoeffding"),
            (ratio_b, COLORS["HSR"], "o", "LLL-Bernstein")):
        ax.fill_between(x, mu - sd, mu + sd, color=color, alpha=0.15, lw=0, zorder=2)
        ax.plot(x, mu, color=color, marker=marker, label=label, zorder=3)
    ax.plot(x, ratio_b_lpr, color=COLORS["RR"], ls="--", lw=1.3, label="LLL-Bernstein (LPR)", zorder=3)
    ax.yaxis.set_major_locator(MultipleLocator(0.5))
    ax.set_ylim(top=max((ratio_h[0] + ratio_h[1]).max(), (ratio_b[0] + ratio_b[1]).max()) + 0.6)
    ax.set_ylabel("Bound / best peak load")
    size_axis(ax, sizes)
    legend_top(ax, ncol=3)
    save(fig, path)


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Figures, tables and values of Appendix A.")
    parser.add_argument("--results", type=Path, default=HERE / "thesis_results",
                        help="folder with exact.csv, runs.csv.gz, bounds.csv (default: thesis_results)")
    parser.add_argument("--out", type=Path, default=HERE / "report", help="output folder (default: report)")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    exact, runs, bounds = load(args.results)
    missing = [m for m in METHODS if m not in set(runs.method) or m not in set(bounds.algo_short)]
    if missing:
        raise SystemExit(f"{args.results}: no runs or bounds of {', '.join(missing)}; the report compares "
                         "the seven methods (run experiment.py for the missing ones)")
    n_of = exact["n"].to_numpy()
    sizes = list(dict.fromkeys(int(v) for v in n_of))
    n_inst = len(exact)
    x = np.arange(1, n_inst + 1)

    gap = per_instance(runs, "gap")
    gap_sd = per_instance(runs, "gap", how="std")
    tim = per_instance(runs, "execution_time")
    gap2 = {m: np.round(gap[m], 2) for m in METHODS}

    # ---- summary table: mean gap, mean time, Friedman average rank ----------
    friedman = friedmanchisquare(*[gap[m] for m in METHODS])
    ranks = np.vstack([rankdata([gap[m][i] for m in METHODS]) for i in range(n_inst)]).mean(axis=0)
    avg_rank = dict(zip(METHODS, ranks))
    order = sorted(METHODS, key=lambda m: avg_rank[m])
    summary = pd.DataFrame([{"Method": m, "Mean gap (%)": f"{gap2[m].mean():.2f}",
                             "Mean time (s)": fmt_time(tim[m].mean()),
                             "Average rank": f"{avg_rank[m]:.3f}"} for m in order])
    friedman_txt = f"chi2_F={friedman.statistic:.2f}, p={friedman.pvalue:.2e}"
    with open(out / "table_summary.csv", "w", newline="", encoding="utf-8") as f:
        summary.to_csv(f, index=False)
        f.write(f"Friedman test,{friedman_txt},,\n")

    # ---- pairwise Wilcoxon, Holm ---------------------------------------------
    pairs = list(combinations(order, 2))
    raw_p = np.array([wilcoxon(gap2[b], gap2[a]).pvalue for a, b in pairs])
    adj = dict(zip(pairs, holm(raw_p)))
    wtab = pd.DataFrame("", index=order[1:], columns=order[:-1])
    for (a, b), p in adj.items():
        wtab.loc[b, a] = fmt_p(p)
    wtab.index.name = ""
    wtab.to_csv(out / "table_wilcoxon.csv", encoding="utf-8")
    n_sig = sum(p < ALPHA for p in adj.values())

    # ---- figures -------------------------------------------------------------
    style()
    top = 1.05 * max((gap[m] + gap_sd[m]).max() for m in METHODS)     # same scale for (a) and (b)
    fig_gap(out / "appA_gap_leading.pdf", x, gap, gap_sd, LEADING, sizes, top)
    fig_gap(out / "appA_gap_trailing.pdf", x, gap, gap_sd, TRAILING, sizes, top, reference="HSR")
    fig_time(out / "appA_time.pdf", x, tim, sizes)

    b = bounds.copy()
    b["rH"] = b["ULH"] / b["f_star"]
    b["rB"] = b["ULB"] / b["f_star"]
    pv = {k: b.pivot(index="inst_id", columns="algo_short", values=k).sort_index()[METHODS] for k in ("rH", "rB")}
    ratio_h = (pv["rH"].mean(axis=1).to_numpy(), pv["rH"].std(axis=1).to_numpy())
    ratio_b = (pv["rB"].mean(axis=1).to_numpy(), pv["rB"].std(axis=1).to_numpy())
    fig_bounds(out / "appA_bounds.pdf", x, ratio_h, ratio_b, pv["rB"]["LPR"].to_numpy(), sizes)

    # ---- values quoted in the text -------------------------------------------
    status = exact["status"].to_numpy()
    small = n_of <= 50
    hsr_better = int(np.sum(gap["HSR"][small] < gap["RR"][small]))
    hsr_equal_small = [int(i) + 1 for i in np.where(small & (gap["HSR"] == gap["RR"]))[0]]
    large_runs = runs[runs.instance_id.isin(np.where(~small)[0])]
    pk = {m: large_runs[large_runs.method == m].sort_values(["instance_id", "run"])["peak_load"].to_numpy()
          for m in ("HSR", "RR")}
    gh_first, gh_rest = tim["GH"][0], tim["GH"][1:].max()
    fast = {m: tim[m].max() for m in ("RR", "SA", "HSG", "HSR")}
    largest = n_of == n_of.max()
    tighter = int((bounds["ULB"] < bounds["ULH"]).sum())
    cls_b = b.groupby("n")["rB"].mean()
    cls_lpr = b[b.algo_short == "LPR"].groupby("n")["rB"].mean()
    cls_min = b.groupby(["n", "algo_short"])["rB"].mean().unstack()
    lpr_tightest = all(cls_min.loc[n].idxmin() == "LPR" for n in cls_min.index)
    mg = {m: gap2[m].mean() for m in METHODS}
    lines = [
        "Appendix A, Summary of Computational Results: values quoted in the text",
        f"results: {args.results}",
        "",
        f"instances: {n_inst} ({len(sizes)} sizes x {INSTANCES_PER_SIZE}), runs per method and instance: "
        f"{int(runs.groupby(['method', 'instance_id']).size().max())}",
        f"Gurobi proves optimality on {int((status == 1).sum())} of {n_inst} instances; "
        f"time limit reached on {int((status == 0).sum())}",
        f"Friedman: {friedman_txt}",
        f"Holm-adjusted pairwise Wilcoxon tests significant at alpha={ALPHA}: {n_sig} of {len(pairs)}",
        "  leading chain " + " < ".join(order[:4]) + ": adjacent p = "
        + ", ".join(fmt_p(adj[(order[k], order[k + 1])]) for k in range(3)),
        f"  LPR vs HSL p = {fmt_p(adj[tuple(sorted(('LPR', 'HSL'), key=order.index))])}, "
        f"LPR vs SA p = {fmt_p(adj[tuple(sorted(('LPR', 'SA'), key=order.index))])}",
        f"HSR vs RR, n <= 50: HSR mean gap strictly lower on {hsr_better} of {int(small.sum())} instances; "
        f"equal on instance(s) {hsr_equal_small} (mean gaps there: HSR "
        f"{[round(float(gap['HSR'][i - 1]), 4) + 0.0 for i in hsr_equal_small]}, RR "
        f"{[round(float(gap['RR'][i - 1]), 4) + 0.0 for i in hsr_equal_small]})",
        f"HSR vs RR, n >= 75: identical peak load in {int(np.sum(pk['HSR'] == pk['RR']))} of {pk['HSR'].size} "
        f"runs ({int((~small).sum())} instances)",
        f"initialization of SA: gap lowered by {mg['SA'] - mg['HSG']:.1f} (greedy, HSG), "
        f"{mg['SA'] - mg['HSR']:.1f} (resampling, HSR), {mg['SA'] - mg['HSL']:.1f} (LP rounding, HSL) points",
        f"GH mean time: {gh_first:.4f} s on the first instance, at most {gh_rest:.6f} s on the others",
        "max per-instance mean time: " + ", ".join(f"{m} {v:.3f} s" for m, v in fast.items()),
        f"LPR mean time on the largest configuration (n={int(n_of.max())}): {tim['LPR'][largest].mean():.2f} s "
        f"(max per instance {tim['LPR'][largest].max():.2f} s)",
        f"LLL-Bernstein strictly tighter than LLL-Hoeffding in {tighter} of {len(bounds)} method-instance pairs",
        "mean LLL-Bernstein ratio (bound / best peak load) per size, over the seven methods: "
        + ", ".join(f"n={int(n)} {v:.2f}" for n, v in cls_b.items()),
        "  with the marginals of LPR: " + ", ".join(f"n={int(n)} {v:.2f}" for n, v in cls_lpr.items()),
        f"  LPR gives the tightest mean LLL-Bernstein bound in every configuration: {lpr_tightest}",
        "",
        "Table: summary",
        summary.to_string(index=False),
        f"Friedman test: {friedman_txt}",
        "",
        "Table: Holm-adjusted p-values (* significant)",
        wtab.to_string(),
    ]
    (out / "numbers.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
