"""
experiment.py -- the protocol of Appendix A ("Summary of Computational Results"),
as run for the thesis:

  1. 40 instances, five per configuration (n, T) in {(20,48), (30,48), (40,72),
     (50,72), (75,96), (100,96), (150,120), (200,120)}, m = ceil(n/3) chargers,
     generated from the seed 2561;
  2. Gurobi (MILP, 30-minute limit) on every instance: the reference peak load
     of the optimality gaps;
  3. grid-search tuning of every method (5 trials per instance and parameter
     set on the 40 instances; lowest mean gap, then lowest mean time);
  4. 100 runs per method and instance with the tuned parameters (run seed
     2561 + 1000 * instance + run);
  5. the LLL-Hoeffding and LLL-Bernstein bounds of every method and instance,
     from the charging marginals of its 100 runs.

Usage:
    python experiment.py
        the full protocol -> results/   (days: Gurobi alone may take 22 x 30 min)
    python experiment.py --exact-from thesis_results/exact.csv --params-from thesis_results/params.json
        reuses the Gurobi reference and the tuned parameters of the thesis
        (thesis_results/): only steps 4 and 5
    ... --thesis-gaps
        with --exact-from thesis_results/exact.csv: the gaps computed as in the
        thesis (see "Gurobi references of the thesis" below)
    --methods GH RR ...      a subset of the seven methods
    --out FOLDER             output folder (default results/)
Then:
    python report.py --results results --out results/report

Outputs (folder --out):
    instances.pkl              the 40 instances
    exact.csv                  Gurobi: peak load, time, status (1 optimal, 0 time limit) per instance
                               (thesis_results/exact.csv: also peak_load_earlier, see below)
    tuning/<method>.csv        mean gap and mean time of every parameter set
    params.json                tuned parameters of every method
    raw/results_<method>.pkl   every run, schedule included (input of the bounds; large)
    runs.csv.gz                per method, instance and run: peak load, gap (%), time (s)
    bounds.csv                 per method and instance: ULH, ULB, f_star (best peak load found)

Gurobi references of the thesis. Gurobi was run twice on the 40 instances. The
runs of GH, RR, LPR, SA, HSG and HSR, made before the second Gurobi run, have
their gaps computed against the first one (thesis_results/exact.csv, column
peak_load_earlier); those of HSL, made after it, against the second one (column
peak_load). The two agree on the 18 instances solved to optimality (up to the
last bits of the floating-point values) and differ on 19 of the 22 instances
stopped at the time limit, where the second run found better incumbents. The
second run is the reference of everything else: the status of every instance,
and f_star of the bounds (best of Gurobi and of all runs). With --thesis-gaps,
the gaps are computed in the same way, which reproduces every gap of the thesis
bit for bit; without it, every method's gaps are computed against peak_load.

Reproducibility. The instances, the Gurobi values on the 18 instances it solves
to optimality and the runs of GH, RR, SA, HSG and HSR are reproduced exactly
(with the Gurobi references, parameters and --thesis-gaps of the thesis, every
peak load and gap of these five methods equals the thesis value). LPR and HSL
draw the repair slots inside a Numba-compiled function (weighted_sample_slots),
whose generator np.random.seed does not reach: their thesis runs cannot be
replayed bit for bit. This script also seeds Numba's generator with the run
seed, so that a new run of LPR and HSL is repeatable. Times depend on the
machine; Gurobi's incumbents on the 22 instances it stops at the time limit
may too.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit

import ppmsp as P

HERE = Path(__file__).resolve().parent

SEED = 2561
SIZES_N = [20, 30, 40, 50, 75, 100, 150, 200]
SIZES_T = [48, 48, 72, 72, 96, 96, 120, 120]
INSTANCES_PER_SIZE = 5
N_TRIALS = 5                 # tuning: runs per instance and parameter set
N_EXECUTIONS = 100           # evaluation: runs per instance
GUROBI_TIME_LIMIT = 1800.0   # seconds
# thesis: the methods whose runs followed the second Gurobi run (gaps against peak_load);
# the others' gaps were computed against the first run (peak_load_earlier)
THESIS_SECOND_REFERENCE = {"HSL"}

_SA = {"T_0": [50.0, 100.0, 200.0], "T_min": [0.01, 0.1, 1.0], "alpha_c": [0.90, 0.95, 0.98],
       "L": [30, 50, 80], "N": [10000], "alpha_p": [0.1, 0.3, 0.5]}
# (short name, full name, function, parameter grid): the grids of the thesis run
METHODS = [
    ("GH", "Greedy Heuristic", P.greedy_constructive_heuristic, {"given_P_max": [None]}),
    ("RR", "Randomized Resampling", P.moser_tardos_inspired_algorithm, {"N": [10000], "given_P_max": [0.0]}),
    ("LPR", "LP-Based Rounding", P.lp_based_rounding_algorithm, {"num_trials": [10, 30, 50], "given_P_max": [0.0]}),
    ("SA", "Simulated Annealing", P.simulated_annealing, {**_SA, "given_P_max": [None]}),
    ("HSG", "Hybrid SA-Greedy", P.hybrid_sa_greedy, {**_SA, "given_P_max": [None]}),
    ("HSR", "Hybrid SA-Resampling", P.hybrid_sa_resampling,
     {"N_init": [1000], "alpha": [0.5, 0.7, 0.9], **_SA, "given_P_max": [0.0]}),
    ("HSL", "Hybrid SA-LP", P.hybrid_sa_lp, {"num_trials_lp": [1, 3, 5], **_SA, "given_P_max": [None]}),
]


@njit(cache=False)
def _seed_numba(seed):
    np.random.seed(seed)


def seeded(fn):
    """Seeds Numba's generator with the run seed as well (NumPy's is seeded by the method)."""
    def run(instance, seed=None, **params):
        if seed is not None:
            _seed_numba(int(seed) % (2 ** 32))
        return fn(instance, seed=seed, **params)
    run.__name__ = fn.__name__
    return run


def instance_params() -> dict:
    return {"n": SIZES_N, "T": SIZES_T, "m": [int(math.ceil(n / 3)) for n in SIZES_N]}


def exact_from_csv(path: Path) -> dict:
    df = pd.read_csv(path, float_precision="round_trip")
    out = {}
    for r in df.to_dict("records"):
        out[int(r["instance_id"])] = {"peak_load": float(r["peak_load"]), "execution_time": float(r["execution_time"]),
                                      "status": int(r["status"])}
        if "peak_load_earlier" in r:
            out[int(r["instance_id"])]["peak_load_earlier"] = float(r["peak_load_earlier"])
    return out


def write_exact(exact: dict, instances, path: Path) -> None:
    rows = []
    for i in range(len(instances)):
        row = {"instance_id": i, "n": int(instances[i][5]), "m": int(instances[i][6]), "T": int(instances[i][7]),
               "peak_load": exact[i]["peak_load"]}
        if "peak_load_earlier" in exact[i]:
            row["peak_load_earlier"] = exact[i]["peak_load_earlier"]
        row.update(execution_time=exact[i]["execution_time"], status=exact[i]["status"])
        rows.append(row)
    pd.DataFrame(rows).to_csv(path, index=False)


def gap_reference(exact: dict, short: str, thesis_gaps: bool) -> dict:
    """The Gurobi reference of the gaps of a method: peak_load, or with thesis_gaps the
    reference the thesis used for it (peak_load_earlier except for HSL)."""
    if not thesis_gaps or short in THESIS_SECOND_REFERENCE:
        return exact
    return {i: dict(e, peak_load=e["peak_load_earlier"]) for i, e in exact.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Protocol of Appendix A.")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--exact-from", type=Path, help="exact.csv to reuse instead of running Gurobi")
    parser.add_argument("--params-from", type=Path, help="params.json to reuse instead of tuning")
    parser.add_argument("--methods", nargs="+", choices=[m[0] for m in METHODS], help="subset of the methods")
    parser.add_argument("--thesis-gaps", action="store_true",
                        help="gaps against the Gurobi reference the thesis used for each method "
                             "(needs --exact-from thesis_results/exact.csv)")
    args = parser.parse_args()
    out = args.out
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "tuning").mkdir(exist_ok=True)
    methods = [m for m in METHODS if not args.methods or m[0] in args.methods]

    # 1. instances
    instances = P.generate_instances_batch(INSTANCES_PER_SIZE, instance_params(), SEED)
    P.save_pickle(instances, out / "instances.pkl")

    # 2. Gurobi reference
    if args.exact_from:
        exact = exact_from_csv(args.exact_from)
        print(f"Gurobi reference read from {args.exact_from}")
        if args.thesis_gaps and not all("peak_load_earlier" in e for e in exact.values()):
            parser.error("--thesis-gaps: the exact.csv given has no column peak_load_earlier")
    elif args.thesis_gaps:
        parser.error("--thesis-gaps needs --exact-from thesis_results/exact.csv")
    else:
        exact = P.run_exact_solver_all_instances(instances, GUROBI_TIME_LIMIT)
    write_exact(exact, instances, out / "exact.csv")

    # 3. tuning
    params_file = out / "params.json"
    params = json.loads(params_file.read_text()) if params_file.exists() else {}
    if args.params_from:
        params.update({k: v for k, v in json.loads(Path(args.params_from).read_text()).items()
                       if k in [m[1] for m in methods]})
        print(f"tuned parameters read from {args.params_from}")
    else:
        for short, name, fn, grid in methods:
            best, data = P.tune_algorithm(name, seeded(fn), instances, grid, N_TRIALS, exact, SEED)
            pd.DataFrame(data["summary"]).to_csv(out / "tuning" / f"{short}.csv", index=False)
            params[name] = best
    params_file.write_text(json.dumps(params, indent=2))

    # 4. evaluation: 100 runs per instance
    rows = []
    runs_file = out / "runs.csv.gz"
    if runs_file.exists():
        old = pd.read_csv(runs_file, float_precision="round_trip")
        rows = old[~old.method.isin([m[0] for m in methods])].to_dict("records")
    for short, name, fn, _ in methods:
        result = P.evaluate_algorithm_all_instances(name, seeded(fn), instances, params[name], N_EXECUTIONS,
                                                    gap_reference(exact, short, args.thesis_gaps), SEED)
        P.save_pickle(result, out / "raw" / f"results_{name}.pkl")
        rows += [{"method": short, "instance_id": r["instance_id"], "run": r["run"],
                  "peak_load": float(r["peak_load"]), "gap": float(r["gap"]),
                  "execution_time": float(r["execution_time"])} for r in result["results"]]
    runs = pd.DataFrame(rows)
    runs.to_csv(runs_file, index=False)

    # 5. bounds: f_star = best peak load of Gurobi and of every run of every method
    f_star = {}
    for i in range(len(instances)):
        best = min([exact[i]["peak_load"]] + runs.loc[runs.instance_id == i, "peak_load"].tolist())
        f_star[i] = best if np.isfinite(best) else None
    records = []
    for short, name, _, _ in METHODS:
        pkl = out / "raw" / f"results_{name}.pkl"
        if not pkl.exists():
            continue
        for i, inst in enumerate(instances):
            _, _, det = P.compute_ulh_ulb(inst, str(pkl), i, verbose=False)
            records.append({"inst_id": i, "n": int(inst[5]), "T_slots": int(inst[7]),
                            "inst_num": i % INSTANCES_PER_SIZE + 1, "f_star": f_star[i], "algo": name,
                            "algo_short": short, "R_valid": det["R_valid"], "d": det["d"],
                            "baseline": det["baseline"], "ULH": det["ULH"], "ULB": det["ULB"]})
    pd.DataFrame(records).to_csv(out / "bounds.csv", index=False)
    print(f"\nresults written to {out}\nnext: python report.py --results {out} --out {out / 'report'}")


if __name__ == "__main__":
    sys.exit(main())
