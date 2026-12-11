"""
appendix.py  --  the figure, tables and quoted values of the "Summary of
Computational Results" of Appendices B, C and D, from the per-instance data of
a study (the Data folders of its Results Analysis, or thesis_results/).

Inputs, in the analysis folder of the study (same layout as Results Analysis/):
    <Objective|Hypervolume> Comparison/Data/<study>_<method>.csv
    Execution Time Comparison/Data/<study>_<method>.csv
        per instance: Mean, Std (and other columns) over the runs
    Multi-objective Indicators/<study>_<IGD+|Epsilon|Spacing>.csv   (Appendices C and D)
        per instance and method: "mean (std)"

Outputs (folder out_dir):
    appB_objective.pdf | appC_hv.pdf | appD_hv.pdf
        mean over the runs of every instance and method, +/- one standard
        deviation (band truncated at zero)
    table_summary.csv    mean objective (or hypervolume), Friedman average rank,
                         mean time (Appendix B: and average rank on the time),
                         Friedman test(s)
    table_pairwise.csv   every pair: Cliff's delta (positive favours the first
                         method), Wilcoxon signed-rank p-value, significant at the
                         Bonferroni threshold alpha / number of pairs
    numbers.txt          the other values quoted in the section

Statistics (as in the thesis): the unit is the instance, each method being
summarised by its mean over the runs; Friedman test and average ranks (rank 1 =
best); pairwise Wilcoxon signed-rank tests (scipy defaults) with the Bonferroni
threshold; Cliff's delta of the per-instance means.
"""

from __future__ import annotations

import csv
import os
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

OBJ_MONO, OBJ_MULTI, TIME = "Objective Comparison", "Hypervolume Comparison", "Execution Time Comparison"
INDICATORS = "Multi-objective Indicators"
LABELS = {"NSGA2": "NSGA-II", "NSGA3": "NSGA-III"}
STYLE = {  # colour, marker (colour-blind-safe palette of the thesis)
    "MOCS": ("#0072B2", "o"), "NSGA2": ("#E69F00", "s"), "NSGA3": ("#009E73", "^"),
    "MOPSO": ("#CC79A7", "D"), "MOGWO": ("#D55E00", "v"),
    "CS": ("#0072B2", "o"), "GA": ("#E69F00", "s"), "PSO": ("#009E73", "^"), "GWO": ("#D55E00", "D"),
}
CLASS_NAMES = ["Small", "Medium", "Moderate", "Large"]
CLASS_N = [50, 100, 150, 200]          # numbers of vehicles of the size classes of the appendices

SPECS = {
    "appendix_b": dict(figure="appB_objective", block=OBJ_MONO, ylabel="Unmet-demand fraction",
                       quantity="objective", higher_is_better=False,
                       methods=["GA", "PSO", "GWO", "CS"], legend=["CS", "GA", "PSO", "GWO"],
                       obj_decimals=3, rank_decimals=3, time_decimals=2, time_tests=True, indicators=False,
                       ytick=1.0),
    "appendix_c": dict(figure="appC_hv", block=OBJ_MULTI, ylabel="Hypervolume", quantity="hypervolume",
                       higher_is_better=True, methods=["NSGA2", "NSGA3", "MOCS", "MOPSO", "MOGWO"],
                       legend=["MOCS", "NSGA2", "NSGA3", "MOPSO", "MOGWO"],
                       obj_decimals=3, rank_decimals=2, time_decimals=2, time_tests=False, indicators=True,
                       ytick=0.05),
    "appendix_d": dict(figure="appD_hv", block=OBJ_MULTI, ylabel="Hypervolume", quantity="hypervolume",
                       higher_is_better=True, methods=["NSGA2", "NSGA3", "MOCS", "MOPSO", "MOGWO"],
                       legend=["MOCS", "NSGA2", "NSGA3", "MOPSO", "MOGWO"],
                       obj_decimals=3, rank_decimals=2, time_decimals=1, time_tests=False, indicators=True,
                       ytick=0.1),
}


def label(m: str) -> str:
    return LABELS.get(m, m)


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------

def _read_block(root: str, block: str, study: str, methods: Sequence[str]):
    """ids, {method: per-instance mean}, {method: per-instance std}."""
    means, stds, ids = {}, {}, None
    for m in methods:
        path = os.path.join(root, block, "Data", f"{study}_{m}.csv")
        with open(path, encoding="utf-8") as fh:
            rows = sorted(csv.DictReader(fh), key=lambda r: int(r["Instance"]))
        these = [int(r["Instance"]) for r in rows]
        if ids is None:
            ids = these
        elif these != ids:
            raise ValueError(f"{path}: instances differ from those of {methods[0]}")
        means[m] = np.array([float(r["Mean"]) for r in rows])
        stds[m] = np.array([float(r["Std"]) if r["Std"] not in ("", "nan") else 0.0 for r in rows])
    return ids, means, stds


def _read_indicator(root: str, study: str, name: str, methods: Sequence[str]) -> Optional[Dict[str, float]]:
    """Mean over the instances of the per-instance mean of an indicator."""
    path = os.path.join(root, INDICATORS, f"{study}_{name}.csv")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return {m: float(np.mean([float(r[label(m)].split(" ")[0]) for r in rows if r[label(m)]])) for m in methods}


def class_label(name: str) -> str:
    """Label of a size class on the figure, e.g. "small" -> "Small ($n=50$)"."""
    for cname, n in zip(CLASS_NAMES, CLASS_N):
        if name.strip().lower() == cname.lower():
            return f"{cname} ($n={n}$)"
    return name


def default_classes(ids: Sequence[int]) -> List[Tuple[str, List[int]]]:
    """The four size classes of the appendices, the instances split in equal consecutive groups."""
    k = len(ids) // len(CLASS_N)
    if k == 0 or k * len(CLASS_N) != len(ids):
        return []
    return [(class_label(name), list(ids[j * k:(j + 1) * k])) for j, name in enumerate(CLASS_NAMES)]


# ----------------------------------------------------------------------------
# statistics
# ----------------------------------------------------------------------------

def cliff_delta(a, b, higher_is_better: bool) -> float:
    """Cliff's delta of a against b, positive when a is better."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    gt = int(np.sum(a[:, None] > b[None, :]))
    lt = int(np.sum(a[:, None] < b[None, :]))
    d = (gt - lt) / (a.size * b.size)
    return d if higher_is_better else -d


def avg_ranks(M: np.ndarray, higher_is_better: bool) -> np.ndarray:
    """Friedman average ranks, rank 1 = best (ties averaged)."""
    return rankdata(-M if higher_is_better else M, axis=1).mean(axis=0)


def magnitude(d: float) -> str:
    a = abs(d)
    return "negligible" if a < 0.147 else "small" if a < 0.33 else "medium" if a < 0.474 else "large"


# ----------------------------------------------------------------------------
# figure
# ----------------------------------------------------------------------------

def _figure(path: str, ids, means, stds, spec, classes) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, MultipleLocator

    rc = {"font.family": "serif", "font.serif": ["cmr10", "Computer Modern Roman", "DejaVu Serif"],
          "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
          "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
          "legend.fontsize": 9, "axes.spines.top": False, "axes.spines.right": False,
          "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#dddddd", "grid.linewidth": 0.6,
          "lines.linewidth": 1.3, "lines.markersize": 2.8}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(6.4, 2.75))
        x = np.arange(1, len(ids) + 1)
        for m in spec["legend"]:
            color, marker = STYLE.get(m, (None, "o"))
            mu, sd = means[m], stds[m]
            ax.fill_between(x, np.maximum(mu - sd, 0.0), mu + sd, color=color, alpha=0.15, lw=0, zorder=2)
            ax.plot(x, mu, color=color, marker=marker, label=label(m), zorder=3)
        ax.set_xlim(0.5, len(ids) + 0.5)
        ax.xaxis.set_major_locator(FixedLocator(list(x)))
        ax.set_xticklabels([str(i) for i in ids])
        ax.set_xlabel("Instance")
        ax.set_ylabel(spec["ylabel"])
        if not spec["higher_is_better"]:
            ax.set_ylim(bottom=0)
        top = max(float((means[m] + stds[m]).max()) for m in spec["legend"])
        lo = ax.get_ylim()[0]
        ax.set_ylim(lo, top + 0.12 * (top - lo))
        ax.yaxis.set_major_locator(MultipleLocator(spec["ytick"]))
        pos = {i: k + 1 for k, i in enumerate(ids)}
        for j, (name, members) in enumerate(classes):
            xs = [pos[i] for i in members if i in pos]
            if not xs:
                continue
            if j > 0:
                ax.axvline(min(xs) - 0.5, color="#777777", lw=0.8, ls=(0, (2, 2)), zorder=1)
            ax.text((min(xs) + max(xs)) / 2, 0.985, name, transform=ax.get_xaxis_transform(),
                    ha="center", va="top", color="#555555", fontsize=8)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(spec["legend"]), frameon=False,
                  handlelength=1.8, columnspacing=1.2, handletextpad=0.5, borderaxespad=0.2)
        fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


# ----------------------------------------------------------------------------
# main entry
# ----------------------------------------------------------------------------

def _p(p: float) -> str:
    return f"{p:.2e}" if p < 0.01 else f"{p:.3f}"


def write_appendix(root: str, study: str, out_dir: str, classes: Optional[List[Tuple[str, List[int]]]] = None,
                   alpha: float = 0.05, verbose: bool = True) -> Dict:
    """The outputs of the appendix of `study` (appendix_b, appendix_c, appendix_d) from the analysis
    folder `root`; returns the computed values."""
    spec = SPECS[study]
    methods, hib = spec["methods"], spec["higher_is_better"]
    ids, mo, so = _read_block(root, spec["block"], study, methods)
    ids_t, mt, _ = _read_block(root, TIME, study, methods)
    if ids_t != ids:
        raise ValueError("objective and time data cover different instances")
    if classes is None:
        classes = default_classes(ids)
    else:
        classes = [(class_label(name), list(members)) for name, members in classes]
    os.makedirs(out_dir, exist_ok=True)
    M = np.column_stack([mo[m] for m in methods])
    T = np.column_stack([mt[m] for m in methods])
    n_inst = len(ids)

    # summary table
    rk = dict(zip(methods, avg_ranks(M, hib)))
    rkt = dict(zip(methods, avg_ranks(T, False)))
    fr = friedmanchisquare(*M.T)
    frt = friedmanchisquare(*T.T)
    order = sorted(methods, key=lambda m: rk[m])
    od, rd, td = spec["obj_decimals"], spec["rank_decimals"], spec["time_decimals"]
    head = ["Method", f"Mean {spec['quantity']}", "Average rank", "Mean time (s)"]
    if spec["time_tests"]:
        head.append("Average rank (time)")
    rows = []
    for m in order:
        r = [label(m), f"{mo[m].mean():.{od}f}", f"{rk[m]:.{rd}f}", f"{mt[m].mean():.{td}f}"]
        if spec["time_tests"]:
            r.append(f"{rkt[m]:.2f}")
        rows.append(r)
    fr_txt = f"chi2_F={fr.statistic:.2f}, p={fr.pvalue:.2e}"
    frt_txt = f"chi2_F={frt.statistic:.2f}, p={frt.pvalue:.2e}"
    with open(os.path.join(out_dir, "table_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        w.writerows(rows)
        w.writerow([f"Friedman test ({spec['quantity']})", fr_txt])
        if spec["time_tests"]:
            w.writerow(["Friedman test (time)", frt_txt])

    # pairwise table
    pairs = list(combinations(methods, 2))
    thr = alpha / len(pairs)
    prow = []
    for a, b in pairs:
        p = float(wilcoxon(mo[a], mo[b]).pvalue)
        d = cliff_delta(mo[a], mo[b], hib)
        prow.append((a, b, d, p, p < thr))
    with open(os.path.join(out_dir, "table_pairwise.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Pair", "Cliff's delta (positive favours the first)", "Wilcoxon p-value",
                    f"Significant (Bonferroni threshold {thr:.4f})"])
        for a, b, d, p, s in prow:
            w.writerow([f"{label(a)} vs. {label(b)}", f"{d:+.3f}", _p(p), "yes" if s else "no"])

    # figure
    _figure(os.path.join(out_dir, spec["figure"] + ".pdf"), ids, mo, so, spec, classes)

    # values quoted in the text
    best = M.max(axis=1, keepdims=True) if hib else M.min(axis=1, keepdims=True)
    wins = {m: int(np.sum(np.isclose(M[:, j], best[:, 0]))) for j, m in enumerate(methods)}
    rank_inst = rankdata(-M if hib else M, axis=1)
    always = {m: sorted({float(v) for v in rank_inst[:, j]}) for j, m in enumerate(methods)}
    time_order = rankdata(T, axis=1)
    lines = [f"{study}: values quoted in the Summary of Computational Results",
             f"data: {root}", "",
             f"instances: {n_inst}",
             f"Friedman test on the {spec['quantity']}: {fr_txt}"]
    if spec["time_tests"]:
        lines.append(f"Friedman test on the time: {frt_txt}")
    lines += [f"Bonferroni threshold: {alpha} / {len(pairs)} = {thr:.4f}",
              f"significant pairs: {sum(s for *_, s in prow)} of {len(pairs)}"
              + "; not significant: " + (", ".join(f"{label(a)} vs. {label(b)} (p={_p(p)}, delta={d:+.3f})"
                                                for a, b, d, p, s in prow if not s) or "none"),
              "instances on which each method has the best mean (ties counted): "
              + ", ".join(f"{label(m)} {wins[m]}" for m in order),
              "ranks taken by each method over the instances: "
              + ", ".join(f"{label(m)} {always[m]}" for m in order),
              "time rank of each method over the instances (1 = fastest): "
              + ", ".join(f"{label(m)} {sorted({float(v) for v in time_order[:, j]})}"
                          for j, m in enumerate(methods)),
              "mean time of the best-ranked method / mean time of each other method: "
              + ", ".join(f"{label(m)} {mt[order[0]].mean() / mt[m].mean():.3f}" for m in order[1:])]
    if spec["indicators"]:
        for name in ("IGD+", "Epsilon", "Spacing"):
            v = _read_indicator(root, study, name, methods)
            if v:
                lines.append(f"mean {name} (lower is better): "
                             + ", ".join(f"{label(m)} {v[m]:.4g}" for m in sorted(methods, key=v.get)))
    lines += ["", f"mean {spec['quantity']} over the instances, unrounded: "
              + ", ".join(f"{label(m)} {mo[m].mean():.6f}" for m in order),
              "mean time (s) over the instances, unrounded: "
              + ", ".join(f"{label(m)} {mt[m].mean():.6f}" for m in order)]
    lines += ["", f"per-instance mean {spec['quantity']} (std):",
              "Instance," + ",".join(label(m) for m in methods)]
    for k, i in enumerate(ids):
        lines.append(f"{i}," + ",".join(f"{mo[m][k]:.4f} ({so[m][k]:.4f})" for m in methods))
    lines += ["", "per-instance mean time (s):", "Instance," + ",".join(label(m) for m in methods)]
    for k, i in enumerate(ids):
        lines.append(f"{i}," + ",".join(f"{mt[m][k]:.3f}" for m in methods))
    lines += ["", "Table: summary", ",".join(head)] + [",".join(r) for r in rows]
    lines += ["", "Table: pairwise (Cliff's delta, positive favours the first; Wilcoxon p)"]
    lines += [f"{label(a)} vs. {label(b)}: delta={d:+.3f} ({magnitude(d)}), p={_p(p)}, "
              f"{'significant' if s else 'not significant'}" for a, b, d, p, s in prow]
    with open(os.path.join(out_dir, "numbers.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    if verbose:
        print("\n".join(lines[:16]))
    return {"ranks": rk, "friedman": fr, "pairs": prow, "wins": wins}
