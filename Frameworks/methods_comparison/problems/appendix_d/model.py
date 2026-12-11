"""
model.py -- Appendix D of the thesis (appendix_multilevel.tex of the
manuscript): tri-objective EV charging scheduling with heterogeneous
power-level chargers.

The operators, the objectives, the instance sampling, the exact residue-graph
solver of the energy-overshoot subproblem (Problem PD) and the verifiers are
the code of the thesis, unchanged. What is adapted to the current frameworks is
the last section (the instance suite as a function, the interface of methods_comparison)
and the data file (acn_sessions.pkl: the same sessions as requests_data.pkl).
The parameters are in parameters.py. This folder is identical in every
framework that uses it.

Objectives   (peak load kW, mean proportional tardiness, mean proportional
             energy overshoot), deterministic, all minimised.
"""

import heapq
import math
import pickle
from math import ceil
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from numba import njit
from scipy.stats import gaussian_kde

from . import parameters as P
from .parameters import *  # noqa: F401,F403  (the constants, under their names in the thesis code)

PROBLEM_NAME = "appendix_d"
CODE = "appendix_d"
APPENDIX_D_DIR = Path(__file__).resolve().parent
OBJECTIVE_NAMES = ["Peak load (kW)", "Mean proportional tardiness", "Mean proportional energy overshoot"]
REQUESTS_DATA = None


# ═══════════════════════════════════════════════════════════════════════════════
# MODEL & INSTANCE GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

def _load_requests_data() -> np.ndarray:
    global REQUESTS_DATA
    if REQUESTS_DATA is not None:
        return REQUESTS_DATA

    candidates = []
    if "__file__" in globals():
        candidates.extend([
            Path(__file__).with_name("acn_sessions.pkl"),
            Path(__file__).resolve().parent / "acn_sessions.pkl",
        ])

    candidates.extend([
        Path.cwd() / "acn_sessions.pkl",
        Path.cwd() / "problems" / "acn_sessions.pkl",
    ])

    for path in candidates:
        if path.exists():
            with open(path, "rb") as f:
                REQUESTS_DATA = pickle.load(f)
            return REQUESTS_DATA

    raise FileNotFoundError(
        "acn_sessions.pkl not found next to chapter6.py or in the project root."
    )


def _load_or_mock_requests_hours(seed: int = 123) -> np.ndarray:
    global REQUESTS_DATA
    if REQUESTS_DATA is not None:
        return np.asarray(REQUESTS_DATA, dtype=np.float64).copy()

    REQUESTS_DATA = _load_requests_data()
    return np.asarray(REQUESTS_DATA, dtype=np.float64).copy()


def _sample_from_requests(n: int, requests: np.ndarray, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()

    arrivals = requests[:, 0]
    kde = gaussian_kde(arrivals)

    chosen_indices = []
    k = 0
    max_attempts = n * 200
    attempts = 0

    while k < n and attempts < max_attempts:
        sample = kde.resample(10, seed=rng.integers(int(1e9)))[0]
        distances = np.abs(arrivals[:, None] - sample[None, :])
        idxs = np.argmin(distances, axis=0)
        for i in idxs:
            if i not in chosen_indices:
                chosen_indices.append(int(i))
                k += 1
                if k == n:
                    break
        attempts += 10

    if k < n:
        raise RuntimeError(f"Could not find {n} distinct indices after {max_attempts} attempts.")

    return np.array(chosen_indices)


def simulate_instance(
    requests: Optional[np.ndarray] = None,
    n: int = 20,
    m: int = 10,
    charging_powers: Optional[np.ndarray] = None,
    tau: float = 0.25,
    seed: Optional[int] = None,
) -> tuple:
    if requests is None:
        requests = _load_requests_data()

    if charging_powers is None:
        charging_powers = DEFAULT_CHARGING_POWERS

    rng = np.random.default_rng(seed)
    idx = _sample_from_requests(n, requests, rng)
    data = requests[idx]

    arrivals = np.asarray(data[:, 0], dtype=np.float64)
    departures = np.asarray(data[:, 1], dtype=np.float64)
    required_energy = np.asarray(data[:, 2], dtype=np.float64)

    arrival_departure_energy = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        arrival_slot = int(np.ceil(arrivals[i] / tau))
        departure_slot = int(np.ceil(departures[i] / tau))
        departure_slot = max(departure_slot, arrival_slot)
        arrival_departure_energy[i, 0] = arrival_slot
        arrival_departure_energy[i, 1] = departure_slot
        arrival_departure_energy[i, 2] = required_energy[i]

    K = len(charging_powers)
    chargers = np.zeros((m, 1 + K), dtype=np.float64)
    for j in range(m):
        chargers[j, 0] = float(np.ceil(rng.uniform(0.0, 8.0) / tau))
        n_powers = int(rng.integers(1, min(4, K + 1)))
        powers = rng.choice(charging_powers, n_powers, replace=False)
        chargers[j, 1:1 + n_powers] = powers

    min_power = float(np.min(charging_powers))
    max_energy = float(np.max(required_energy))
    max_p = int(ceil(max_energy / (tau * min_power))) + 1

    residue_tables = _build_all_residue_tables(chargers)
    Instance = (arrival_departure_energy, chargers, float(tau), int(max_p), residue_tables)
    return Instance


# ============================================================================
# NUMBA HELPER FUNCTIONS
# ============================================================================

@njit
def random_choice(x, size=1, replace=True, p=None):
    n = len(x)
    selected = np.zeros(size, dtype=np.int32)
    possible_indices = np.arange(n)

    if p is None:
        p = np.ones(n, dtype=np.float64) / n

    for i in range(size):
        cdf = np.cumsum(p)
        r = np.random.rand()
        picked = 0
        for index, threshold in enumerate(cdf):
            if r <= threshold:
                selected[i] = x[possible_indices[index]]
                picked = index
                break

        if replace is False and size > 1:
            possible_indices = np.delete(possible_indices, picked)
            p = np.array([a for k, a in enumerate(p) if k != picked])
            p = p / p.sum()

    return selected


def _dijkstra_residue_table(scaled_powers_sorted):
    """Builds the residue-graph shortest-path table for one charger's sorted,
    integer-scaled power levels (Proposition prop:pd-exact / Algorithm
    alg:residue-build in appendix_multilevel.tex). Runs once per charger at instance
    generation time, in plain Python (not njit) -- this precompute is what
    lets the njit query at solve time (solve_pd) be an O(m) table lookup
    instead of re-solving Problem PD from scratch on every call."""
    n = len(scaled_powers_sorted)
    mod = int(scaled_powers_sorted[0])
    d = np.full(mod, -1, dtype=np.int64)
    coin = np.full(mod, -1, dtype=np.int64)
    prev = np.full(mod, -1, dtype=np.int64)
    d[0] = 0
    if n == 1:
        return mod, d, coin, prev

    denominations = scaled_powers_sorted[1:]
    pq = [(0, 0)]
    while pq:
        dist_r, r = heapq.heappop(pq)
        if dist_r > d[r]:
            continue
        for idx in range(len(denominations)):
            w = int(denominations[idx])
            nr = (r + w) % mod
            nd = dist_r + w
            if d[nr] == -1 or nd < d[nr]:
                d[nr] = nd
                coin[nr] = idx + 1
                prev[nr] = r
                heapq.heappush(pq, (nd, nr))
    return mod, d, coin, prev


def _build_all_residue_tables(chargers):
    """Precomputes the residue-graph table of Algorithm alg:residue-build for
    every charger once (chargers are fixed for the whole run), padded into
    fixed-shape arrays so the njit solver can index them directly."""
    m_chargers = chargers.shape[0]
    per_charger = []
    max_mod = 1
    max_n = 1
    for j in range(m_chargers):
        levels = chargers[j, 1:]
        levels = np.sort(levels[levels > 0])
        scaled = np.round(levels * 10.0).astype(np.int64)
        mod, d, coin, prev = _dijkstra_residue_table(scaled)
        per_charger.append((scaled, mod, d, coin, prev))
        max_mod = max(max_mod, mod)
        max_n = max(max_n, len(scaled))

    res_n = np.zeros(m_chargers, dtype=np.int64)
    res_mod = np.zeros(m_chargers, dtype=np.int64)
    res_scaled = np.zeros((m_chargers, max_n), dtype=np.int64)
    res_d = np.full((m_chargers, max_mod), -1, dtype=np.int64)
    res_coin = np.full((m_chargers, max_mod), -1, dtype=np.int64)
    res_prev = np.full((m_chargers, max_mod), -1, dtype=np.int64)

    for j, (scaled, mod, d, coin, prev) in enumerate(per_charger):
        res_n[j] = len(scaled)
        res_mod[j] = mod
        res_scaled[j, :len(scaled)] = scaled
        res_d[j, :mod] = d
        res_coin[j, :mod] = coin
        res_prev[j, :mod] = prev

    return (res_n, res_mod, res_scaled, res_d, res_coin, res_prev)


@njit
def solve_pd(target, n_j, mod_j, scaled_j, d_j, coin_j, prev_j):
    """Exact solution of Problem~PD (Proposition prop:pd-exact / Algorithm
    alg:residue-query): returns the coin counts x_1,...,x_N -- indexed the
    same as the caller's sorted power levels -- achieving the minimum-cost
    cover of `target` on this charger's precomputed residue table."""
    T = int(ceil(target * 10.0 - 1e-6))
    if T < 1:
        T = 1
    x = np.zeros(n_j, dtype=np.int64)

    if n_j == 1:
        w = scaled_j[0]
        cnt = (T + w - 1) // w
        if cnt < 1:
            cnt = 1
        x[0] = cnt
        return x

    best_r = 0
    best_total = -1
    for r in range(mod_j):
        dr = d_j[r]
        if dr < 0:
            continue
        if dr >= T:
            total = dr
        else:
            k = (T - dr + mod_j - 1) // mod_j
            total = dr + k * mod_j
        if best_total < 0 or total < best_total:
            best_total = total
            best_r = r

    dr = d_j[best_r]
    if dr < T:
        x[0] = (T - dr + mod_j - 1) // mod_j

    r = best_r
    while r != 0:
        c = coin_j[r]
        x[c] += 1
        r = prev_j[r]

    if np.sum(x) == 0:
        x[0] = 1
    return x


def verify_pd_optimality(n_trials: int = 500, seed: int = 2024, verbose: bool = True) -> None:
    """Cross-checks solve_pd against an independent unbounded-coin-change DP
    (not the residue-graph construction it is meant to verify) on random
    small instances -- empirical evidence, alongside the proof of
    Proposition prop:pd-exact in appendix_multilevel.tex, that Algorithm
    alg:residue-query returns the true optimum of Problem~PD."""
    rng = np.random.default_rng(seed)
    for trial in range(n_trials):
        n_powers = int(rng.integers(1, 4))
        levels = np.sort(rng.choice(DEFAULT_CHARGING_POWERS, n_powers, replace=False))
        scaled = np.round(levels * 10.0).astype(np.int64)
        target = float(rng.uniform(0.5, 120.0))
        T = int(ceil(target * 10.0 - 1e-6))

        bound = T + int(scaled[-1])
        reachable = np.zeros(bound + 1, dtype=bool)
        reachable[0] = True
        for s in range(1, bound + 1):
            for w in scaled:
                if s - w >= 0 and reachable[s - w]:
                    reachable[s] = True
                    break
        brute_total = next(s for s in range(T, bound + 1) if reachable[s])

        mod, d, coin, prev = _dijkstra_residue_table(scaled)
        n_j = len(scaled)
        best_solution = solve_pd(target, n_j, mod, scaled, d, coin, prev)
        solved_total = int(np.sum(best_solution * scaled))

        if solved_total != brute_total:
            raise AssertionError(
                f"[verify_pd_optimality] trial {trial}: solve_pd returned total "
                f"{solved_total} but brute-force optimum is {brute_total} "
                f"(levels={levels}, target={target})."
            )
        if solved_total < T:
            raise AssertionError(
                f"[verify_pd_optimality] trial {trial}: solved_total {solved_total} < T {T} (infeasible)."
            )

    if verbose:
        print(f" [Stage 0] solve_pd matches brute-force DP optimum on {n_trials}/{n_trials} random trials.")


@njit
def find_availability(schedule, j, Instance):
    requests, chargers, tau, max_p, _ = Instance
    sub_schedule = schedule[schedule[:, 0] == j + 1]
    sub_schedule = sub_schedule[np.argsort(sub_schedule[:, 1])]
    N = len(sub_schedule)
    availability = np.zeros((N + 1, 2), dtype=np.int32)
    if N > 0:
        availability[0] = np.array([int(chargers[j, 0]), sub_schedule[0, 1] - 1])
        for k in range(1, N):
            availability[k] = np.array([sub_schedule[k - 1, 2] + 1, sub_schedule[k, 1] - 1])
        availability[N] = np.array([sub_schedule[N - 1, 2] + 1, INFINITY])
    else:
        availability[0] = np.array([int(chargers[j, 0]), INFINITY])
    return availability


@njit
def find_candidate_charging_periods(i, required_slots, availability, Instance):
    requests, chargers, tau, max_p, _ = Instance
    candidate_charging_periods = []
    for k in range(len(availability)):
        if availability[k, 1] == INFINITY:
            candidate_charging_periods.append(k)
        elif availability[k, 1] - max(availability[k, 0], int(requests[i, 0])) + 1 >= required_slots:
            candidate_charging_periods.append(k)
    return np.array(candidate_charging_periods)


@njit
def place_vehicle_on_charger(i, j, schedule, sigma, Instance):
    requests, chargers, tau, max_p, residue_tables = Instance
    res_n, res_mod, res_scaled, res_d, res_coin, res_prev = residue_tables
    schedule = schedule.copy()

    schedule[i, 3:] *= 0

    charger_power_levels = chargers[j, 1:]
    charger_power_levels = charger_power_levels[charger_power_levels > 0]
    # solve_pd expects power levels sorted increasing (Algorithm
    # alg:residue-query) and returns counts indexed into THAT sorted order --
    # charger_power_levels must be pre-sorted here so best_solution[k] and
    # charger_power_levels[k] refer to the SAME power level below; otherwise
    # energy_distribution silently pairs each count with the wrong power
    # value, which can undershoot the requested energy.
    charger_power_levels = np.sort(charger_power_levels)

    availability = find_availability(schedule, j, Instance)

    n_j = res_n[j]
    mod_j = res_mod[j]
    best_solution = solve_pd(
        requests[i, 2] / tau, n_j, mod_j,
        res_scaled[j, :n_j], res_d[j, :mod_j], res_coin[j, :mod_j], res_prev[j, :mod_j],
    )
    p_ij = int(np.sum(best_solution))

    if p_ij == 0:
        p_ij = 1

    energy_distribution = np.zeros(p_ij, dtype=np.float64)
    v = 0
    for k in range(len(best_solution)):
        x = best_solution[k]
        if x > 0:
            energy_distribution[v:v + x] = charger_power_levels[k]
            v += x
    np.random.shuffle(energy_distribution)

    candidate_charging_periods = find_candidate_charging_periods(i, p_ij, availability, Instance)

    N = len(candidate_charging_periods)
    if N == 0:
        ts = max(int(chargers[j, 0]), int(requests[i, 0]))
        te = ts + p_ij - 1
        schedule[i, 0:3] = [j + 1, ts, te]
        schedule[i, 3:3 + p_ij] = energy_distribution
        return schedule

    probabilities = (N - np.arange(N)) / (N * (N + 1) / 2)
    k = int(random_choice(candidate_charging_periods, p=probabilities)[0])

    B = max(availability[k, 0], int(requests[i, 0]))
    if availability[k, 1] == INFINITY:
        ts = B + int(np.abs(sigma * np.random.randn()))
    else:
        upper = int(availability[k, 1]) - p_ij + 2 - int(B)
        if upper <= 0:
            upper = 1
        ts = int(B) + np.random.randint(0, upper)

    te = ts + p_ij - 1
    schedule[i, 0:3] = [j + 1, ts, te]
    schedule[i, 3:3 + p_ij] = energy_distribution

    return schedule


@njit
def generate_random_schedule(Instance, sigma):
    requests, chargers, tau, max_p, _ = Instance
    n = len(requests)
    m = len(chargers)
    schedule = np.zeros((n, 3 + max_p), dtype=np.float64)
    vehicles_indexes = np.arange(n)
    np.random.shuffle(vehicles_indexes)
    for idx in range(n):
        i = vehicles_indexes[idx]
        j = np.random.randint(m)
        schedule = place_vehicle_on_charger(i, j, schedule, sigma, Instance)
    return schedule


@njit
def _f(schedule, Instance):
    requests, chargers, tau, max_p, _ = Instance
    n, m = len(requests), len(chargers)

    Total_tardiness = 0.0
    # Excess_energy = fraction of energy DELIVERED BEYOND what was requested
    # (over-provisioning/waste), MINIMISED. solve_pd is exact and always
    # covers at least the requested energy (an undershoot is infeasible by
    # construction), so an actual shortfall never occurs here -- the
    # meaningful, non-trivial quantity to minimise is how much MORE than
    # necessary gets delivered, not a shortfall (which would be ~always 0
    # under this model and give the optimiser no signal).
    Excess_energy = 0.0

    T1 = int(np.min(schedule[:, 1]))
    T2 = int(np.max(schedule[:, 2]))
    Wg = np.zeros(T2 - T1 + 1, dtype=np.float64)
    for i in range(n):
        Total_tardiness += max((schedule[i, 2] - requests[i, 1]) / requests[i, 1], 0.0)
        Excess_energy += max((tau * np.sum(schedule[i, 3:]) - requests[i, 2]) / requests[i, 2], 0.0)

        for t in range(int(schedule[i, 1]), int(schedule[i, 2]) + 1):
            Wg[t - T1] += schedule[i, 3 + t - int(schedule[i, 1])]

    return np.array([np.max(Wg), Total_tardiness / n, Excess_energy / n])


@njit
def _FN(schedule, sigma, pc, Instance):
    requests, chargers, tau, max_p, _ = Instance
    n, m = len(requests), len(chargers)
    schedule = schedule.copy()
    for _ in range(ceil(pc * n)):
        i = np.random.randint(n)
        j = np.random.randint(m)
        schedule = place_vehicle_on_charger(i, j, schedule, sigma, Instance).copy()
    return schedule


@njit
def _crossover(solutions, sigma, Instance):
    requests, chargers, tau, max_p, _ = Instance
    n, m = len(requests), len(chargers)
    N = len(solutions)
    child = np.zeros_like(solutions[0])
    for i in range(n):
        k = np.random.randint(N)
        if i == 0:
            # Nothing is placed in `child` yet, so the first vehicle can
            # never conflict with anything -- copy its session directly from
            # the drawn parent instead of paying for a re-solve of Problem PD
            # via place_vehicle_on_charger. Same base case as the GCO of Appendix C.
            child[i] = solutions[k, i].copy()
            continue

        Done = False
        for i_ in range(i):
            cond1 = child[i_, 1] <= solutions[k, i, 1] <= child[i_, 2]
            cond2 = solutions[k, i, 1] <= child[i_, 1] <= solutions[k, i, 2]
            cond3 = cond1 or cond2
            if i != i_ and solutions[k, i, 0] == child[i_, 0] and cond3:
                child = place_vehicle_on_charger(i, int(solutions[k, i, 0]) - 1, child, sigma, Instance).copy()
                Done = True
                break
        if not Done:
            child[i] = solutions[k, i].copy()
    return child


# ============================================================================
# SOLVER-FACING FUNCTIONS
# ============================================================================

@njit
def objective_function(solution: np.ndarray, problem_params: tuple) -> np.ndarray:
    _, _, _, _, Instance = problem_params
    return _f(np.asarray(solution, dtype=np.float64), Instance)


@njit
def Generate_Solution(problem_params: tuple) -> np.ndarray:
    _, lam, _, _, Instance = problem_params
    return generate_random_schedule(Instance, lam)


@njit
def Perturb(solution: np.ndarray, problem_params: tuple) -> np.ndarray:
    perc_perturb, lam, _, _, Instance = problem_params
    return _FN(np.asarray(solution, dtype=np.float64), lam, perc_perturb, Instance)


@njit
def Crossover(parents_array: np.ndarray, problem_params: tuple) -> np.ndarray:
    _, lam, _, _, Instance = problem_params
    return _crossover(np.asarray(parents_array, dtype=np.float64), lam, Instance)


# ═══════════════════════════════════════════════════════════════════════════════
# SCHEDULE VERIFIER
# ═══════════════════════════════════════════════════════════════════════════════

def check_schedule_feasibility(schedule, Instance, label="schedule", eps=None):
    requests, chargers, tau, max_p, _ = Instance
    eps = VERIFIER_EPS if eps is None else eps

    requests = np.asarray(requests, dtype=np.float64)
    chargers = np.asarray(chargers, dtype=np.float64)
    schedule = np.asarray(schedule, dtype=np.float64)

    n = len(requests)
    m = len(chargers)

    assert schedule.shape == (n, 3 + max_p), (
        f"[{label}] SHAPE FAIL -- expected {(n, 3 + max_p)}, got {schedule.shape}."
    )

    for i in range(n):
        charger = int(round(schedule[i, 0]))
        start = int(round(schedule[i, 1]))
        end = int(round(schedule[i, 2]))
        arrival = int(round(requests[i, 0]))

        if charger < 1 or charger > m:
            raise AssertionError(
                f"[{label}] CHARGER FAIL -- vehicle {i} charger {charger} outside [1,{m}]."
            )

        if end < start:
            raise AssertionError(
                f"[{label}] INTERVAL FAIL -- vehicle {i} has end {end} < start {start}."
            )

        if start < arrival:
            raise AssertionError(
                f"[{label}] ARRIVAL FAIL -- vehicle {i} starts at {start} before arrival {arrival}."
            )

        charger_open = int(round(chargers[charger - 1, 0]))
        if start < charger_open:
            raise AssertionError(
                f"[{label}] OPEN FAIL -- vehicle {i} starts at {start} before charger {charger} opens at {charger_open}."
            )

        interval_len = end - start + 1
        if interval_len <= 0:
            raise AssertionError(
                f"[{label}] LENGTH FAIL -- vehicle {i} nonpositive interval length {interval_len}."
            )

        slot_powers = np.asarray(schedule[i, 3:], dtype=np.float64)
        positive_mask = slot_powers > eps
        n_positive = int(np.sum(positive_mask))

        if n_positive != interval_len:
            raise AssertionError(
                f"[{label}] POWER-LENGTH FAIL -- vehicle {i} has interval length {interval_len} "
                f"but {n_positive} positive slot powers."
            )

        if np.any(slot_powers[:interval_len] <= eps):
            raise AssertionError(
                f"[{label}] ZERO-IN-BLOCK FAIL -- vehicle {i} has nonpositive power inside its charging block."
            )

        if np.any(slot_powers[interval_len:] > eps):
            raise AssertionError(
                f"[{label}] TAIL FAIL -- vehicle {i} has positive power after its charging block."
            )

        allowed_powers = chargers[charger - 1, 1:]
        allowed_powers = allowed_powers[allowed_powers > eps]
        if len(allowed_powers) == 0:
            raise AssertionError(
                f"[{label}] CHARGER-POWERS FAIL -- charger {charger} has no positive power level."
            )

        for pwr in slot_powers[:interval_len]:
            ok = np.any(np.abs(allowed_powers - pwr) <= eps)
            if not ok:
                raise AssertionError(
                    f"[{label}] POWER-COMPAT FAIL -- vehicle {i} uses power {pwr} "
                    f"not available on charger {charger}."
                )

        delivered = tau * float(np.sum(slot_powers[:interval_len]))
        requested = float(requests[i, 2])
        if delivered < requested - eps:
            raise AssertionError(
                f"[{label}] ENERGY-SUFFICIENCY FAIL (cst6) -- vehicle {i} delivered "
                f"{delivered} < requested {requested}."
            )

    for c in range(1, m + 1):
        assigned = []
        for i in range(n):
            if int(round(schedule[i, 0])) == c:
                assigned.append((int(round(schedule[i, 1])), int(round(schedule[i, 2])), i))
        assigned.sort(key=lambda x: x[0])

        for a in range(len(assigned)):
            s1, e1, i1 = assigned[a]
            for b in range(a + 1, len(assigned)):
                s2, e2, i2 = assigned[b]
                if not (e1 < s2 or e2 < s1):
                    raise AssertionError(
                        f"[{label}] OVERLAP FAIL -- charger {c}: vehicles {i1},{i2} "
                        f"intervals [{s1},{e1}] and [{s2},{e2}] overlap."
                    )


# ═══════════════════════════════════════════════════════════════════════════════
# THE INSTANCE SUITE AND THE INTERFACE OF THE FRAMEWORKS
# ═══════════════════════════════════════════════════════════════════════════════

def n_chargers(n: int) -> int:
    return math.ceil(n / P.VEHICLES_PER_CHARGER)


def _load_or_mock_requests() -> np.ndarray:
    return _load_or_mock_requests_hours()


def suite_instance(inst_id: int) -> tuple:
    """Instance `inst_id` (1-based) of the suite."""
    i = inst_id - 1
    n = P.SIZE_CLASSES[i // P.INSTANCES_PER_CLASS]
    return simulate_instance(requests=_load_or_mock_requests(), n=n, m=n_chargers(n), tau=P.DEFAULT_TAU,
                             seed=P.INSTANCE_SEED_BASE + i)


def generate_instances() -> List[tuple]:
    """The suite of the thesis: 20 instances, 5 per size, m = ceil(n / 3)."""
    return [suite_instance(k) for k in range(1, len(P.SIZE_CLASSES) * P.INSTANCES_PER_CLASS + 1)]


def instance_class(Instance: tuple) -> str:
    return P.CLASS_LABELS[P.SIZE_CLASSES.index(int(Instance[0].shape[0]))]


def size_classes() -> Dict[str, List[int]]:
    """Ids (1-based, order of generate_instances) of every size class, without
    generating the instances."""
    out, k = {}, 0
    for label in P.CLASS_LABELS[:len(P.SIZE_CLASSES)]:
        out[label] = list(range(k + 1, k + 1 + P.INSTANCES_PER_CLASS))
        k += P.INSTANCES_PER_CLASS
    return out


def instance_features(Instance: tuple) -> Dict[str, float]:
    """Numeric descriptors of the instance (size n, ...)."""
    requests, chargers = Instance[0], Instance[1]
    return {"n": float(requests.shape[0]),
            "m": float(chargers.shape[0]),
            "energy_per_charger_kwh": float(np.sum(requests[:, 2]) / chargers.shape[0]),
            "levels_per_charger": float(np.mean(np.sum(chargers[:, 1:] > 0, axis=1)))}


def build_problem_params(params: Dict[str, Any], Instance: Any) -> tuple:
    """The `problem_params` tuple the operators expect, reading the tunable
    problem-level parameters out of `params`."""
    perc_perturb = float(params.get("perc_perturb", DEFAULT_PERC_PERTURB))
    lam = float(params.get("lam", DEFAULT_LAM))
    return (perc_perturb, lam, 0.0, 1, Instance)


def solution_shape(Instance: tuple) -> tuple:
    return (int(Instance[0].shape[0]), 3 + int(Instance[3]))


def evaluate_objective(instance: Any, solution: Any) -> np.ndarray:
    """The objectives of a schedule, in a single call to `objective_function`."""
    return objective_function(np.asarray(solution, dtype=np.float64), build_problem_params({}, instance))
