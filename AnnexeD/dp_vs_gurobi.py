"""
dp_vs_gurobi.py  --  Appendix D: the exact residue-graph algorithm of the
energy-overshoot subproblem (Problem PD) against Gurobi.

Problem PD: given the power levels w_1 < w_2 < ... < w_N (kW) of a charger and
a covering target e_i / tau (e_i the energy still required by a vehicle, tau
the slot duration), find non-negative integers x_1, ..., x_N minimizing

    sum_k w_k x_k   subject to   sum_k w_k x_k >= e_i / tau.

The residue-graph algorithm (BuildResidueTable + SolvePD, Proposition "Exact
solution of Problem PD") is implemented here independently of the model of
the metaheuristic study (Frameworks/methods_comparison/problems/appendix_d),
so that its agreement with Gurobi is a genuine cross-check.

1200 synthetic instances, four classes of 300 by number N of power levels:
small N in {2,3}, medium N in {4,5,6}, moderate N in {7,8,9}, large N in
{10,12,15}; N distinct levels drawn in [3.0, 50.0] kW (step 0.1 kW),
e_i ~ Uniform(2, 80) kWh, tau = 5 min. Each instance is solved by both
methods; the script checks that both return the optimum and reports the
execution times.

Requirements: numpy, gurobipy (with a Gurobi licence).

Usage:
    python dp_vs_gurobi.py
        runs the benchmark (a few minutes)
    python dp_vs_gurobi.py --table-from thesis_results/dp_gurobi_per_instance.csv
        rebuilds the table from a per-instance file without solving anything;
        thesis_results/ holds the per-instance file of the run reported in
        Appendix D, from which the table of the appendix is rebuilt exactly
    --out FOLDER
        output folder (default: results/ next to this script)

Outputs (folder results/ next to this script, or --out; overwritten at every run):
    dp_gurobi_per_instance.csv   one row per instance (1200 rows)
    dp_gurobi_table.csv          the table of Appendix D (Table "Residue-graph
                                 algorithm versus Gurobi: execution time"):
                                 per class, mean (std) of the times in ms and
                                 the speed-up (ratio of the mean times)

Times are measured: run nothing else on the machine meanwhile. The values of
the two methods and the instances are reproduced exactly; the times depend
on the machine (hence thesis_results/ and --table-from).
"""

from __future__ import annotations

import argparse
import csv
import heapq
import math
import time
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

import gurobipy as gp
from gurobipy import GRB


# ============================================================================
# Experimental configuration
# ============================================================================

SEED = 20260726
INSTANCES_PER_SCALE = 300
GUROBI_TIME_LIMIT_S = 5 * 60  # per instance

SCALES: dict[str, List[int]] = {
    "small": [2, 3],
    "medium": [4, 5, 6],
    "moderate": [7, 8, 9],
    "large": [10, 12, 15],
}

POWER_MIN_KW = 3.0
POWER_MAX_KW = 50.0
POWER_STEP_KW = 0.1  # power levels to one decimal place

ENERGY_MIN_KWH = 2.0
ENERGY_MAX_KWH = 80.0
TAU_HOURS = 5.0 / 60.0  # 5-minute slots

OUT_DIR = Path(__file__).resolve().parent / "results"
PER_INSTANCE_CSV = OUT_DIR / "dp_gurobi_per_instance.csv"
TABLE_CSV = OUT_DIR / "dp_gurobi_table.csv"


# ============================================================================
# Residue-graph algorithm (BuildResidueTable + SolvePD)
# ============================================================================

def build_residue_table(scaled_levels: Sequence[int]) -> Tuple[int, List[float]]:
    """BuildResidueTable. `scaled_levels` are the integer-scaled power levels
    W_1 < ... < W_N (W_k = round(10 * w_k)), sorted ascending. Returns (m, d)
    where m = W_1 is the residue modulus and d[r] is the shortest-path
    distance from residue 0 to residue r in the digraph with edges
    r -> (r + W_k) mod m of weight W_k, for k = 2, ..., N."""
    m = scaled_levels[0]
    d = [math.inf] * m
    d[0] = 0.0
    denominations = scaled_levels[1:]

    pq: List[Tuple[float, int]] = [(0.0, 0)]
    while pq:
        dist_r, r = heapq.heappop(pq)
        if dist_r > d[r]:
            continue
        for w in denominations:
            nr = (r + w) % m
            nd = dist_r + w
            if nd < d[nr]:
                d[nr] = nd
                heapq.heappush(pq, (nd, nr))
    return m, d


def solve_pd_dp(scaled_levels: Sequence[int], target_scaled: int) -> Tuple[float, float, float]:
    """SolvePD, with the closed-form value of Proposition "Exact solution of
    Problem PD":

        S*(T') = min_{r=0,...,m-1} d[r] + m * ceil(max(0, T'-d[r]) / m)

    Returns (optimal_value, build_time_seconds, query_time_seconds)."""
    t0 = time.perf_counter()
    m, d = build_residue_table(scaled_levels)
    t1 = time.perf_counter()

    best = math.inf
    for r in range(m):
        dr = d[r]
        if dr == math.inf:
            continue
        if dr >= target_scaled:
            val = dr
        else:
            k = math.ceil((target_scaled - dr) / m)
            val = dr + k * m
        if val < best:
            best = val
    t2 = time.perf_counter()

    return best, (t1 - t0), (t2 - t1)


def _bruteforce_pd(scaled_levels: Sequence[int], target_scaled: int, bound: int) -> float:
    """Reference unbounded coin-covering dynamic program (not the residue-graph
    method), used only by self_check."""
    reachable = np.full(bound + 1, np.inf)
    reachable[0] = 0.0
    for s in range(bound + 1):
        if reachable[s] == np.inf:
            continue
        for w in scaled_levels:
            ns = s + w
            if ns <= bound and reachable[s] + w < reachable[ns]:
                reachable[ns] = reachable[s] + w
    candidates = [reachable[s] for s in range(target_scaled, bound + 1) if reachable[s] < np.inf]
    return min(candidates)


def self_check(n_trials: int = 300, seed: int = 12345) -> None:
    """Checks solve_pd_dp against the brute-force dynamic program on random
    small instances before the benchmark."""
    rng = np.random.default_rng(seed)
    for _ in range(n_trials):
        n_powers = int(rng.integers(1, 6))
        levels_kw = np.sort(rng.choice(np.round(np.arange(3.0, 50.05, 0.1), 1), n_powers, replace=False))
        scaled = [int(round(w * 10)) for w in levels_kw]
        target_scaled = int(rng.integers(1, 400))

        dp_value, _, _ = solve_pd_dp(scaled, target_scaled)
        bound = target_scaled + scaled[-1]
        bf_value = _bruteforce_pd(scaled, target_scaled, bound)

        if dp_value != bf_value:
            raise AssertionError(
                f"Residue-graph algorithm disagrees with brute force: levels={levels_kw}, "
                f"target_scaled={target_scaled}, dp={dp_value}, bruteforce={bf_value}"
            )
    print(f"[self-check] residue-graph algorithm verified against brute force on {n_trials} random trials -- OK")


# ============================================================================
# Gurobi on Problem PD
# ============================================================================

def solve_pd_gurobi(scaled_levels: Sequence[int], target_scaled: int, env: gp.Env,
                    time_limit: float = GUROBI_TIME_LIMIT_S) -> Tuple[float, float, int]:
    """Problem PD as the integer program: minimize sum_k W_k x_k subject to
    sum_k W_k x_k >= T', x_k >= 0 integer.
    Returns (objective_value, wall_clock_seconds, gurobi_status)."""
    n = len(scaled_levels)
    t0 = time.perf_counter()
    with gp.Model(env=env) as model:
        model.Params.TimeLimit = time_limit
        x = model.addVars(n, vtype=GRB.INTEGER, lb=0, name="x")
        expr = gp.quicksum(scaled_levels[k] * x[k] for k in range(n))
        model.setObjective(expr, GRB.MINIMIZE)
        model.addConstr(expr >= target_scaled, name="cover")
        model.optimize()
        t1 = time.perf_counter()
        status = model.Status
        obj_val = model.ObjVal
    return obj_val, (t1 - t0), status


# ============================================================================
# Synthetic instances
# ============================================================================

def generate_instance(n_levels: int, rng: np.random.Generator):
    """One instance with N = n_levels power levels: N distinct levels in
    [3.0, 50.0] kW (to 0.1 kW) and a covering target e_i / tau, with
    e_i ~ Uniform(2, 80) kWh and tau = 5 minutes."""
    grid = np.round(np.arange(POWER_MIN_KW, POWER_MAX_KW + 1e-9, POWER_STEP_KW), 1)
    levels_kw = np.sort(rng.choice(grid, size=n_levels, replace=False))
    scaled_levels = [int(round(w * 10)) for w in levels_kw]

    e_i_kwh = float(rng.uniform(ENERGY_MIN_KWH, ENERGY_MAX_KWH))
    target = e_i_kwh / TAU_HOURS
    target_scaled = max(1, math.ceil(10.0 * target - 1e-9))

    return scaled_levels, target_scaled, levels_kw, e_i_kwh


# ============================================================================
# Benchmark
# ============================================================================

def write_table(per_instance_rows: List[dict]) -> List[dict]:
    """The table of Appendix D: per class, mean (std) of the execution times in
    milliseconds and the speed-up (mean Gurobi time / mean residue-graph time)."""
    table = []
    for scale_name, n_choices in SCALES.items():
        rows = [r for r in per_instance_rows if r["scale"] == scale_name]
        dp_ms = np.array([r["dp_time_s"] for r in rows]) * 1e3
        gu_ms = np.array([r["gurobi_time_s"] for r in rows]) * 1e3
        table.append({
            "Class (N)": f"{scale_name.capitalize()} (N in {{{','.join(str(n) for n in n_choices)}}})",
            "Residue graph (ms)": f"{dp_ms.mean():.2f} ({dp_ms.std(ddof=1):.2f})",
            "Gurobi (ms)": f"{gu_ms.mean():.2f} ({gu_ms.std(ddof=1):.2f})",
            "Speed-up": f"{gu_ms.mean() / dp_ms.mean():.0f}x",
        })
    with open(TABLE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table)
    return table


def set_out_dir(folder: Path) -> None:
    """Writes the outputs to `folder` instead of results/."""
    global OUT_DIR, PER_INSTANCE_CSV, TABLE_CSV
    OUT_DIR = Path(folder).resolve()
    PER_INSTANCE_CSV = OUT_DIR / "dp_gurobi_per_instance.csv"
    TABLE_CSV = OUT_DIR / "dp_gurobi_table.csv"


def table_from_csv(path: Path) -> None:
    """Rebuilds the table of Appendix D from a per-instance CSV written by this
    script (e.g. thesis_results/dp_gurobi_per_instance.csv), without solving."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = [dict(r, dp_time_s=float(r["dp_time_s"]), gurobi_time_s=float(r["gurobi_time_s"]))
                for r in csv.DictReader(f)]
    n_equal = sum(float(r["dp_value"]) == float(r["gurobi_value"]) for r in rows)
    n_optimal = sum(int(r["gurobi_status"]) == GRB.OPTIMAL for r in rows)
    print(f"{path}: residue graph = Gurobi on {n_equal}/{len(rows)} instances; "
          f"Gurobi optimal on {n_optimal}/{len(rows)}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print_table(write_table(rows))


def print_table(table: List[dict]) -> None:
    print(f"Saved the table to {TABLE_CSV}\n")
    print(f"{'Class (N)':<32}{'Residue graph (ms)':<22}{'Gurobi (ms)':<18}{'Speed-up'}")
    for row in table:
        print(f"{row['Class (N)']:<32}{row['Residue graph (ms)']:<22}{row['Gurobi (ms)']:<18}{row['Speed-up']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Appendix D: residue-graph algorithm against Gurobi.")
    parser.add_argument("--table-from", metavar="CSV", type=Path,
                        help="rebuild the table from this per-instance CSV instead of running the benchmark")
    parser.add_argument("--out", metavar="FOLDER", type=Path, default=None,
                        help="output folder (default: results/ next to this script)")
    args = parser.parse_args()
    if args.out is not None:
        set_out_dir(args.out)
    if args.table_from is not None:
        table_from_csv(args.table_from)
        return

    self_check()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    gurobi_env = gp.Env(params={"OutputFlag": 0})

    per_instance_rows = []

    for scale_name, n_choices in SCALES.items():
        print(f"\n=== class '{scale_name}' (N in {n_choices}) ===")
        for instance_idx in range(INSTANCES_PER_SCALE):
            n_levels = int(rng.choice(n_choices))
            scaled_levels, target_scaled, levels_kw, e_i_kwh = generate_instance(n_levels, rng)

            dp_value, dp_build_s, dp_query_s = solve_pd_dp(scaled_levels, target_scaled)
            dp_time_s = dp_build_s + dp_query_s

            gurobi_value, gurobi_time_s, gurobi_status = solve_pd_gurobi(
                scaled_levels, target_scaled, gurobi_env
            )

            gap_pct = 100.0 * (dp_value - gurobi_value) / dp_value if dp_value != 0 else 0.0

            if (instance_idx + 1) % 50 == 0:
                print(f"  {instance_idx + 1}/{INSTANCES_PER_SCALE} instances")

            per_instance_rows.append({
                "scale": scale_name,
                "instance_index": instance_idx,
                "N": n_levels,
                "power_levels_kw": ";".join(f"{w:.1f}" for w in levels_kw),
                "e_i_kwh": e_i_kwh,
                "target_scaled": target_scaled,
                "dp_value": dp_value,
                "dp_build_time_s": dp_build_s,
                "dp_query_time_s": dp_query_s,
                "dp_time_s": dp_time_s,
                "gurobi_value": gurobi_value,
                "gurobi_time_s": gurobi_time_s,
                "gurobi_status": gurobi_status,
                "gap_pct": gap_pct,
            })

    gurobi_env.close()

    with open(PER_INSTANCE_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_instance_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_instance_rows)
    print(f"\nSaved per-instance results to {PER_INSTANCE_CSV}")

    # both methods return the optimum: same value, Gurobi with an optimality certificate
    n_equal = sum(r["dp_value"] == r["gurobi_value"] for r in per_instance_rows)
    n_optimal = sum(r["gurobi_status"] == GRB.OPTIMAL for r in per_instance_rows)
    print(f"Residue graph = Gurobi on {n_equal}/{len(per_instance_rows)} instances; "
          f"Gurobi optimal on {n_optimal}/{len(per_instance_rows)}")

    print_table(write_table(per_instance_rows))


if __name__ == "__main__":
    main()
