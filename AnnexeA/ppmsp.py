"""
ppmsp.py -- the Peak Power Minimization Scheduling Problem (PPMSP) of Appendix A:
instance generator, exact MILP (Gurobi), the seven solution methods (GH, RR, LPR,
SA, HSG, HSR, HSL), the experimental protocol (instances, exact solver, grid-search
tuning, evaluation) and the a priori bounds (LLL-Hoeffding, LLL-Bernstein).

Every function below is the code that produced the results of Appendix A, copied
unchanged from the experiment notebook; experiment.py runs the protocol and
report.py builds the figures and tables of the appendix from its results.

Instance (tuple): see generate_instance. Solution: binary matrix x of shape (n, T),
x[i, t] = 1 when vehicle i charges in slot t.
"""

import math
import os
import pickle
import random
import sys
import time
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from numba import njit
from pulp import GUROBI, LpMinimize, LpProblem, LpStatus, LpVariable, lpSum, value

# the progress messages below contain non-ASCII symbols: never let a console
# encoding (cp1252 on Windows) stop a run because of them
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")



# ==============================================================================
# INSTANCES AND SCHEDULE EVALUATION
# ==============================================================================

def partition_set_completely_random(n: int, m: int) -> np.ndarray:
    """
    Randomly partition n tasks into m machines, guaranteeing every machine
    receives at least one task.

    Args:
        n: Number of tasks
        m: Number of machines

    Returns:
        partition: Array of size n with values in [1, m], dtype int32

    Raises:
        ValueError: If m > n or if n or m are non-positive
    """
    if m > n:
        raise ValueError(
            f"Number of machines (m={m}) cannot exceed number of tasks (n={n})")
    if m <= 0 or n <= 0:
        raise ValueError(
            f"Both n and m must be positive (n={n}, m={m})")

    partition = np.zeros(n, dtype=np.int32)
    partition[:m] = np.arange(1, m + 1, dtype=np.int32)
    partition[m:] = np.random.randint(1, m + 1, size=n - m, dtype=np.int32)
    return partition[np.random.permutation(n)]


def generate_instance(n: int = 10, T: int = 100, m: int = 10,
                      seed: Optional[int] = None) -> Tuple:
    """
    Generate a random PPMSP instance with machine constraints.
    Charger powers are drawn from standard Level 2 EV charger ratings
    (SAE J1772 North America + IEC 62196 Type 2 Europe).
    Processing times are derived from realistic EV battery energy demands.
    The SOC deficit is drawn adaptively to ensure p_i <= floor(0.8 * window_size)
    for every EV i, guaranteeing at least 20% scheduling slack per window.
    P_max is set to 70% of the total installed charging power.

    Args:
        n:    Number of tasks (EVs)
        T:    Time horizon (number of time slots)
        m:    Number of chargers
        seed: Random seed for reproducibility

    Returns:
        Tuple: (partition, start_time, end_time, processing_time,
                power_requirement, n, m, T, P_max)
    """
    LEVEL2_POWERS = np.array([3.3, 6.2, 7.2, 9.6, 11.5,
                               12.0, 14.4, 19.2, 22.0])          # kW
    EV_BATTERY_CAPACITIES_KWH = np.array([
        24.0, 30.0, 40.0, 52.0, 58.0, 62.0,
        64.0, 75.0, 77.0, 82.0, 90.0, 100.0, 105.0
    ])
    SLOT_DURATION_H = 24.0 / T

    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    start_time        = np.zeros(n, dtype=np.int32)
    end_time          = np.zeros(n, dtype=np.int32)
    processing_time   = np.zeros(n, dtype=np.int32)
    power_requirement = np.zeros(n, dtype=np.float32)

    partition = partition_set_completely_random(n, m)

    machine_power = LEVEL2_POWERS[
        np.random.randint(0, len(LEVEL2_POWERS), size=m)
    ]

    for j in range(1, m + 1):
        machine_tasks    = np.where(partition == j)[0]
        N                = len(machine_tasks)
        charger_power_kw = machine_power[j - 1]

        if N == 0:
            continue

        if 2 * N > T:
            step = max(1, T // N)
            for k, i in enumerate(machine_tasks):
                s = k * step + 1
                e = min(s + step - 1, T)
                start_time[i], end_time[i] = s, e
        else:
            times = np.sort(
                np.random.choice(np.arange(1, T + 1), 2 * N, replace=False)
            ).reshape(N, 2)
            for k, i in enumerate(machine_tasks):
                start_time[i], end_time[i] = times[k]

        for i in machine_tasks:
            window_size          = end_time[i] - start_time[i] + 1
            battery_kwh          = np.random.choice(EV_BATTERY_CAPACITIES_KWH)
            target_slots         = max(1, int(np.floor(0.8 * window_size)))
            phi_max              = min(0.95,
                                       (target_slots * charger_power_kw
                                        * SLOT_DURATION_H) / battery_kwh)
            phi_min              = min(0.10, phi_max)
            soc_deficit          = np.random.uniform(phi_min, phi_max)
            energy_needed_kwh    = battery_kwh * soc_deficit
            raw_slots            = energy_needed_kwh / (charger_power_kw * SLOT_DURATION_H)
            processing_time[i]   = int(np.clip(int(np.ceil(raw_slots)), 1, target_slots))
            power_requirement[i] = charger_power_kw

    P_max = 0.7 * float(np.sum(machine_power))

    return (partition, start_time, end_time, processing_time,
            power_requirement, n, m, T, P_max)


@njit
def generate_schedule(instance: Tuple) -> np.ndarray:
    """
    Generate a random feasible schedule by independently sampling exactly
    p_i time slots uniformly at random from the feasibility window of each task.

    Args:
        instance: Problem instance tuple

    Returns:
        x: Feasible schedule matrix (n x T), dtype int32
    """
    partition, start_time, end_time, processing_time, \
        power_requirement, n, m, T, P_max = instance

    x = np.zeros((n, T), dtype=np.int32)
    for i in range(n):
        available = np.arange(start_time[i] - 1, end_time[i])  # 0-indexed
        p = processing_time[i]
        if len(available) >= p:
            chosen = np.random.choice(available, size=p, replace=False)
            x[i, chosen] = 1
        else:
            x[i, available] = 1   # fallback: fill entire window
    return x


@njit
def peak_load_computation(x: np.ndarray, instance: Tuple) -> Tuple:
    """
    Compute power consumption per slot and peak load.

    Args:
        x:        Schedule matrix (n x T), dtype int32
        instance: Problem instance tuple

    Returns:
        power_per_slot: (T,) array of power values, dtype float64
        peak_load:      scalar maximum (float)
    """
    partition, start_time, end_time, processing_time, \
        power_requirement, n, m, T, P_max = instance

    n              = x.shape[0]
    power_per_slot = np.zeros(T, dtype=np.float64)

    for t in range(T):
        for i in range(n):
            if x[i, t] == 1:
                power_per_slot[t] += power_requirement[i]

    peak_load = 0.0
    for t in range(T):
        if power_per_slot[t] > peak_load:
            peak_load = power_per_slot[t]

    return power_per_slot, peak_load


def evaluate_schedule(instance: Tuple, x: np.ndarray) -> Dict:
    """
    Comprehensive evaluation of a schedule against all PPMSP constraints.

    Feasibility requires simultaneously:
      (1) Each task scheduled for exactly p_i slots        [processing time]
      (2) No task scheduled outside its window [s_i, e_i] [time window]
      (3) No two tasks on the same machine active at once  [machine conflict]
      (4) No time slot exceeds P_max                       [power capacity]

    Args:
        instance: Problem instance tuple
        x:        Schedule matrix (n x T), dtype int32

    Returns:
        metrics: Dictionary of performance metrics
    """
    partition, start_time, end_time, processing_time, \
        power_requirement, n, m, T, P_max = instance

    # Power profile
    power_per_slot = np.sum(power_requirement[:, np.newaxis] * x, axis=0)
    peak_power     = float(np.max(power_per_slot)) if T > 0 else 0.0
    avg_power      = float(np.mean(power_per_slot)) if T > 0 else 0.0

    # Power violations
    violations    = int(np.sum(power_per_slot > P_max))
    max_violation = float(np.max(power_per_slot - P_max)) \
                    if violations > 0 else 0.0

    # Processing time
    total_scheduled = np.sum(x, axis=1)
    completion_rate = float(np.sum(total_scheduled == processing_time)) / n \
                      if n > 0 else 0.0

    # Time window violations
    allowed = np.zeros((n, T), dtype=np.int32)
    for i in range(n):
        allowed[i, start_time[i] - 1: end_time[i]] = 1
    window_violations = int(np.sum(x * (1 - allowed)))

    # Machine conflicts (vectorized)
    conflicts = 0
    if partition is not None and m > 0:
        for j in range(1, m + 1):
            mt = np.where(partition == j)[0]
            if len(mt) > 1:
                active_per_slot = np.sum(x[mt, :], axis=0)
                conflicts += int(np.sum(active_per_slot > 1))

    # Utilization
    total_work     = float(np.sum(x))
    utilization    = (total_work / (n * T) * 100.0) if n * T > 0 else 0.0

    is_feasible = (completion_rate   == 1.0 and
                   window_violations == 0   and
                   conflicts         == 0   and
                   violations        == 0)

    return {
        'power_per_slot':    power_per_slot,
        'peak_power':        peak_power,
        'avg_power':         avg_power,
        'violations':        violations,
        'max_violation':     max_violation,
        'window_violations': window_violations,
        'completion_rate':   completion_rate,
        'conflicts':         conflicts,
        'utilization':       utilization,
        'is_feasible':       is_feasible,
    }


# ==============================================================================
# EXACT SOLVER (MILP, GUROBI THROUGH PULP)
# ==============================================================================

def solve_with_milp(instance: Tuple, time_limit: float = 1800.0,
                    verbose: bool = False) -> Tuple[np.ndarray, float, Dict]:
    """
    Solve PPMSP exactly using Mixed-Integer Linear Programming.

    Args:
        instance: Problem instance
        time_limit: Maximum solver time in seconds
        verbose: Whether to print solver output

    Returns:
        x_sol: Optimal schedule (n x T binary matrix)
        optimal_value: Optimal peak power
        stats: Dictionary with solver statistics
    """
    partition, start_time, end_time, processing_time, power_requirement, n, m, T, P_max = instance

    start_solve_time = time.time()

    # Create problem
    prob = LpProblem("MinPeak", LpMinimize)

    # Variables
    x = {}
    for i in range(n):
        for t in range(1, T + 1):
            x[i, t] = LpVariable(f"x_{i}_{t}", cat='Binary')

    P_peak = LpVariable("P_peak", lowBound=0)

    # Objective
    prob += P_peak, "Minimize_Peak_Power"

    # Time window constraints: x_{i,t} = 0 for t not in [s_i, e_i]
    for i in range(n):
        for t in range(1, T + 1):
            if t < start_time[i] or t > end_time[i]:
                prob += (
                    x[i, t] == 0,
                    f"TimeWindow_{i}_{t}"
                )

    # Processing time constraints
    for i in range(n):
        prob += (
            lpSum([x[i, t] for t in range(1, T + 1)]) == processing_time[i],
            f"ProcessingTime_{i}"
        )

    # Peak power constraints
    for t in range(1, T + 1):
        prob += (
            lpSum([power_requirement[i] * x[i, t] for i in range(n)]) <= P_peak,
            f"PeakPower_{t}"
        )

    # Solve with Gurobi
    solver = GUROBI(
        msg=verbose,
        timeLimit=time_limit,
        MIPGap=1e-6,       # tight optimality gap
        Threads=os.cpu_count()          # adjust to your machine
    )
    prob.solve(solver)

    solve_time = time.time() - start_solve_time

    # Extract solution
    x_sol = np.zeros((n, T), dtype=np.int32)
    for i in range(n):
        for t in range(1, T + 1):
            if value(x[i, t]) is not None and value(x[i, t]) > 0.5:
                x_sol[i, t - 1] = 1

    optimal_value = value(P_peak) if value(P_peak) is not None else np.inf

    # Count time window constraints
    num_time_window_constraints = sum(
        1 for i in range(n) for t in range(1, T + 1)
        if t < start_time[i] or t > end_time[i]
    )

    stats = {
        'status': prob.status,
        'solve_time': solve_time,
        'num_variables': n * T + 1,
        'num_constraints': num_time_window_constraints + n + T
    }

    return x_sol, optimal_value, stats


# ==============================================================================
# THE SEVEN SOLUTION METHODS
# ==============================================================================

@njit
def greedy_constructive_heuristic(instance: Tuple, 
                                  given_P_max: Optional[float] = None,
                                  seed: Optional[int] = None) -> Tuple:
    """
    Greedy constructive heuristic for PPMSP.
    
    Prioritizes high-power tasks and assigns them to minimum-load slots.
    
    Args:
        instance: Problem instance tuple
        given_P_max: Target peak power constraint (uses P_max from instance if None)
        seed: Random seed for tie-breaking
        
    Returns:
        x: Schedule matrix (n x T)
        peak_load: Achieved peak power
        history: Convergence history (single value)
        initial_peak: Same as peak_load (no refinement)
        status: 1 if peak_load <= given_P_max, 0 otherwise
        improvement: 0.0 (no iterative improvement)
    """
    if seed is not None:
        np.random.seed(seed)
    
    partition, start_time, end_time, processing_time, power_requirement, n, m, T, P_max = instance
    
    # Determine target constraint
    used_P_max = given_P_max if given_P_max is not None else P_max
    
    # Initialize
    x = np.zeros((n, T), dtype=np.int32)
    P_t = np.zeros(T, dtype=np.float32)
    
    # Sort tasks by power requirement (descending)
    sorted_indices = np.argsort(-power_requirement)
    
    # Schedule each task greedily
    for i in sorted_indices:
        R = processing_time[i]
        available_slots = np.arange(start_time[i] - 1, end_time[i])
        
        while R > 0 and len(available_slots) > 0:
            # Find minimum power among available slots
            min_power = np.inf
            min_count = 0
            
            # First pass: find minimum power
            for t in available_slots:
                if P_t[t] < min_power:
                    min_power = P_t[t]
            
            # Second pass: count slots with minimum power
            for t in available_slots:
                if P_t[t] == min_power:
                    min_count += 1
            
            # Allocate array for minimum slots
            min_slots = np.empty(min_count, dtype=available_slots.dtype)
            idx = 0
            for t in available_slots:
                if P_t[t] == min_power:
                    min_slots[idx] = t
                    idx += 1
            
            # Random tie-breaking
            if len(min_slots) > 0:
                t_star = min_slots[np.random.randint(len(min_slots))]
                
                # Assign
                x[i, int(t_star)] = 1
                P_t[int(t_star)] += power_requirement[i]
                
                # Remove from available
                new_available = np.empty(len(available_slots) - 1, dtype=available_slots.dtype)
                new_idx = 0
                for t in available_slots:
                    if t != t_star:
                        new_available[new_idx] = t
                        new_idx += 1
                available_slots = new_available
                
                R -= 1
            else:
                break
    
    peak_load = np.max(P_t) if len(P_t) > 0 else 0.0
    
    # Determine status based on constraint satisfaction
    status = 1 if peak_load <= used_P_max else 0
    
    # Unified return format
    history = np.array([peak_load])
    initial_peak = peak_load
    improvement = 0.0  # No iterative improvement
    
    return x, peak_load, history, initial_peak, status, improvement


@njit
def moser_tardos_inspired_algorithm(instance, N=10000, given_P_max=0.0, seed=None):
    if seed is not None: np.random.seed(seed)
    partition, start_time, end_time, processing_time, power_requirement, n, m, T, P_max = instance
    used_P_max = given_P_max 
    
    x = generate_schedule(instance)
    history = []  # Initialize history tracking
    
    _, initial_peak = peak_load_computation(x, instance)
    f_best = initial_peak
    x_best = x.copy()
    status = 0

    for k in range(N):
        power_per_slot, peak_load = peak_load_computation(x, instance)
        
        if peak_load < f_best:
            f_best = peak_load
            x_best = x.copy()
            
        history.append(f_best)  # Track best objective at each iteration
            
        P_threshold = peak_load if used_P_max == 0.0 else used_P_max
        
        # 🚨 THE BUG FIX: Use >= instead of > so it catches the actual peak!
        exceeded_indices = np.where(power_per_slot >= P_threshold)[0]
        
        if len(exceeded_indices) == 0: 
            break
        
        # Pick a random violated slot
        t_idx = np.random.choice(exceeded_indices)
        tasks_at_t = np.where(x[:, t_idx] == 1)[0]
        
        if len(tasks_at_t) == 0:
            continue
            
        # IMPROVEMENT 1: THE SCALPEL (Resample only one task, not all of them)
        i = np.random.choice(tasks_at_t)
        
        # Remove it from the schedule
        x[i, :] = 0
        
        # Fast recalculation of the current power profile WITHOUT task i
        current_P_t = np.zeros(T, dtype=np.float64)
        for t_slot in range(T):
            for j in range(n):
                if x[j, t_slot] == 1:
                    current_P_t[t_slot] += power_requirement[j]
        
        # IMPROVEMENT 2: VALLEY FILLING (Place it in the lowest load slots)
        available = np.arange(start_time[i] - 1, end_time[i])
        loads_on_available = np.zeros(len(available), dtype=np.float64)
        
        for idx, t_val in enumerate(available):
            loads_on_available[idx] = current_P_t[t_val]
            
        sorted_indices = np.argsort(loads_on_available)
        
        p_i = processing_time[i]
        best_slots = available[sorted_indices[:p_i]]
        
        x[i, best_slots] = 1

    # Final evaluation check
    _, peak_load = peak_load_computation(x, instance)
    if peak_load < f_best:
        f_best = peak_load
        x_best = x.copy()
        
    history.append(f_best)  # Append final best
    
    # Calculate constraint satisfaction status
    if used_P_max == 0.0:
        status = 1
    else:
        status = 1 if f_best <= used_P_max else 0
        
    # Calculate percentage improvement
    improvement = ((initial_peak - f_best) / initial_peak * 100.0) if initial_peak > 0 else 0.0

    return x_best, f_best, np.array(history), initial_peak, status, improvement


def solve_lp_relaxation(instance: Tuple) -> Tuple[np.ndarray, float]:
    """
    Solve LP relaxation of PPMSP.

    Replace binary constraints x_{i,t} ∈ {0,1} with 0 ≤ x_{i,t} ≤ 1
    while maintaining all other constraints.

    Args:
        instance: Problem instance

    Returns:
        x_tilde: Fractional solution [n x T] with x_{i,t} ∈ [0,1]
        P_LP:    Optimal LP objective value (lower bound)
    """
    partition, start_time, end_time, processing_time, power_requirement, n, m, T, P_max = instance

    prob = LpProblem("PPMSP_LP_Relaxation", LpMinimize)

    # ── Decision variables ───────────────────────────────────────────────────
    x = [[LpVariable(f"x_{i}_{t}", lowBound=0.0, upBound=1.0)
          for t in range(T)]
         for i in range(n)]

    P = LpVariable("P", lowBound=0.0)

    # ── Objective ────────────────────────────────────────────────────────────
    prob += P

    # ── Charging duration constraints ────────────────────────────────────────
    for i in range(n):
        prob += (
            lpSum(x[i][t] for t in range(start_time[i] - 1, end_time[i]))
            == processing_time[i],
            f"duration_{i}"
        )

    # ── Time window: x_{i,t} = 0 outside [s_i, e_i) ────────────────────────
    for i in range(n):
        for t in range(T):
            if t < start_time[i] - 1 or t >= end_time[i]:
                prob += (x[i][t] == 0.0, f"window_{i}_{t}")

    # ── Peak power constraints ───────────────────────────────────────────────
    for t in range(T):
        active = [i for i in range(n)
                  if start_time[i] - 1 <= t < end_time[i]]
        if active:
            prob += (
                lpSum(power_requirement[i] * x[i][t] for i in active) <= P,
                f"peak_{t}"
            )

    # ── Solve with Gurobi ────────────────────────────────────────────────────
    solver = GUROBI(
        msg=False,
        Method=2,        # barrier method — fastest for LP relaxations
        MIPGap=1e-6,       # tight optimality gap
        Threads=os.cpu_count()          # adjust to your machine
    )
    prob.solve(solver)

    # ── Extract solution ─────────────────────────────────────────────────────
    if LpStatus[prob.status] != 'Optimal':
        x_tilde = np.zeros((n, T))
        for i in range(n):
            available = end_time[i] - (start_time[i] - 1)
            if available > 0:
                frac = processing_time[i] / available
                for t in range(start_time[i] - 1, end_time[i]):
                    x_tilde[i, t] = min(frac, 1.0)
        P_LP = float(np.max(
            [np.sum(power_requirement * x_tilde[:, t]) for t in range(T)]
        ))
        return x_tilde, P_LP

    x_tilde = np.array([[value(x[i][t]) or 0.0
                         for t in range(T)]
                        for i in range(n)])
    P_LP = value(P)

    return x_tilde, P_LP


@njit
def weighted_sample_slots(slots: np.ndarray, weights: np.ndarray, k: int) -> np.ndarray:
    """
    Weighted sampling without replacement using accept-reject.
    
    Args:
        slots: Available slots
        weights: Weight for each slot (higher = more likely)
        k: Number of slots to sample
        
    Returns:
        selected: Array of k selected slots
    """
    if len(slots) == 0 or k == 0:
        return np.empty(0, dtype=slots.dtype)
    
    k = min(k, len(slots))
    
    # Normalize weights
    weights = weights / np.sum(weights)
    
    # Sample without replacement
    selected = np.empty(k, dtype=slots.dtype)
    available = slots.copy()
    available_weights = weights.copy()
    
    for idx in range(k):
        # Normalize remaining weights
        available_weights = available_weights / np.sum(available_weights)
        
        # Cumulative distribution
        cumsum = np.cumsum(available_weights)
        
        # Sample
        r = np.random.rand()
        for i in range(len(available)):
            if r <= cumsum[i]:
                selected[idx] = available[i]
                # Remove selected element
                available = np.concatenate((available[:i], available[i+1:]))
                available_weights = np.concatenate((available_weights[:i], available_weights[i+1:]))
                break
    
    return selected


def lp_based_rounding_algorithm(instance: Tuple,
                                num_trials: int = 50,
                                given_P_max: Optional[float] = None,
                                seed: Optional[int] = None) -> Tuple:
    """
    Randomized LP-based rounding algorithm.
    
    Solves LP relaxation, performs probabilistic rounding, and repairs
    violations using peak-aware weighted sampling.
    
    Args:
        instance: Problem instance
        num_trials: Number of independent rounding trials
        given_P_max: Target peak power constraint
        seed: Random seed
        
    Returns:
        x_best: Best feasible schedule found
        f_best: Best peak load achieved
        history: Convergence history (best per trial)
        initial_peak: LP lower bound P^LP
        status: 1 if f_best <= given_P_max, 0 otherwise
        improvement: Improvement over LP bound (%)
    """
    if seed is not None:
        np.random.seed(seed)
    
    partition, start_time, end_time, processing_time, power_requirement, n, m, T, P_max = instance
    
    used_P_max = given_P_max if given_P_max is not None else P_max
    
    # Line 3: Solve LP relaxation
    x_tilde, P_LP = solve_lp_relaxation(instance)
    initial_peak = P_LP  # LP lower bound
    
    x_best = None
    f_best = np.inf
    history = []
    
    # Multi-start: perform multiple rounding trials
    for trial in range(num_trials):
        # Line 4: Randomized rounding
        x = np.zeros((n, T), dtype=np.int32)
        for i in range(n):
            for t in range(start_time[i] - 1, end_time[i]):
                if np.random.rand() < x_tilde[i, t]:
                    x[i, t] = 1
        
        # Lines 5-15: Repair phase
        for i in range(n):
            # Line 6: Count assigned slots
            r_i = np.sum(x[i, start_time[i]-1:end_time[i]])
            
            # Line 7: Compute current peak loads
            P_t = np.array([np.sum(power_requirement * x[:, t]) for t in range(T)])
            
            if r_i < processing_time[i]:
                # Lines 8-10: Underassignment - add slots with low peak
                deficit = processing_time[i] - r_i
                
                # Find unassigned slots in time window
                available_range = np.arange(start_time[i] - 1, end_time[i])
                unassigned = available_range[x[i, available_range] == 0]
                
                if len(unassigned) > 0:
                    # Weight ∝ 1/(P_t + w_i) - prefer low-load slots
                    weights = 1.0 / (P_t[unassigned] + power_requirement[i] + 1e-6)
                    
                    # Sample deficit slots
                    slots_to_add = weighted_sample_slots(unassigned, weights, deficit)
                    x[i, slots_to_add] = 1
                    
            elif r_i > processing_time[i]:
                # Lines 11-13: Overassignment - remove slots with high peak
                surplus = r_i - processing_time[i]
                
                # Find assigned slots in time window
                available_range = np.arange(start_time[i] - 1, end_time[i])
                assigned = available_range[x[i, available_range] == 1]
                
                if len(assigned) > 0:
                    # Weight ∝ P_t - prefer high-load slots for removal
                    weights = P_t[assigned] + 1e-6
                    
                    # Sample surplus slots to remove
                    slots_to_remove = weighted_sample_slots(assigned, weights, surplus)
                    x[i, slots_to_remove] = 0
        
        # Line 16: Compute final peak load
        P_t_final = np.array([np.sum(power_requirement * x[:, t]) for t in range(T)])
        peak_load = np.max(P_t_final) if len(P_t_final) > 0 else 0.0
        
        # Track best solution
        if peak_load < f_best:
            f_best = peak_load
            x_best = x.copy()
        
        history.append(f_best)
    
    # Determine status
    status = 1 if f_best <= used_P_max else 0
    
    # Calculate improvement over LP bound
    improvement = (f_best - P_LP) / P_LP * 100.0 if P_LP > 0 else 0.0
    
    # Line 17: Return best solution
    return x_best, f_best, np.array(history), initial_peak, status, improvement


@njit
def perturb_partial_slot_reassignment(x: np.ndarray, 
                                     instance: Tuple, 
                                     alpha_p: float) -> np.ndarray:
    """
    Perturbation operator: partial slot reassignment.
    
    Removes k = ⌈α_p · p_i*⌉ slots and adds k new slots for randomly selected task i*.
    
    Args:
        x: Current schedule (n x T)
        instance: Problem instance
        alpha_p: Perturbation rate ∈ (0, 1]
        
    Returns:
        x_prime: Perturbed schedule
    """
    partition, start_time, end_time, processing_time, power_requirement, n, m, T, P_max = instance
    
    # Line 3: Random vehicle selection
    i_star = np.random.randint(n)
    
    # Line 4: Copy current schedule
    x_prime = x.copy()
    
    # Line 5: Number of slots to perturb
    k = max(1, int(np.ceil(alpha_p * processing_time[i_star])))
    
    # Line 6: Find currently assigned slots
    assigned_slots = np.where(x_prime[i_star, :] == 1)[0]
    
    # Line 7: Randomly select k slots to remove
    if len(assigned_slots) < k:
        k = len(assigned_slots)  # Can't remove more than assigned
    
    slots_to_remove = np.random.choice(assigned_slots, size=k, replace=False)
    
    # Line 8: Remove selected slots
    x_prime[i_star, slots_to_remove] = 0
    
    # Line 9: Find available slots (unassigned within time window)
    available_range = np.arange(start_time[i_star] - 1, end_time[i_star])
    available_slots = available_range[x_prime[i_star, available_range] == 0]
    
    # Line 10: Randomly select k slots to add
    if len(available_slots) < k:
        k = len(available_slots)  # Can't add more than available
    
    slots_to_add = np.random.choice(available_slots, size=k, replace=False)
    
    # Line 11: Add selected slots
    x_prime[i_star, slots_to_add] = 1
    
    return x_prime


@njit
def simulated_annealing(instance: Tuple, 
                       T_0: float = 100.0, 
                       T_min: float = 0.1, 
                       alpha_c: float = 0.95, 
                       L: int = 100, 
                       N: int = 10000,
                       alpha_p: float = 0.3,
                       given_P_max: Optional[float] = None,
                       seed: Optional[int] = None) -> Tuple:
    """
    Simulated Annealing with random initialization.
    
    Args:
        instance: Problem instance
        T_0: Initial temperature (θ_0 in algorithm)
        T_min: Terminal temperature (θ_min)
        alpha_c: Cooling rate (α_c)
        L: Epoch length
        N: Maximum iterations
        alpha_p: Perturbation rate for partial slot reassignment
        given_P_max: Target peak power constraint
        seed: Random seed
        
    Returns:
        x_best: Best schedule found
        f_best: Best peak load
        history: Convergence history
        initial_peak: Initial peak load
        status: 1 if f_best <= given_P_max, 0 otherwise
        improvement: Improvement percentage
    """
    if seed is not None:
        np.random.seed(seed)
    
    partition, start_time, end_time, processing_time, power_requirement, n, m, T, P_max = instance
    
    used_P_max = given_P_max if given_P_max is not None else P_max
    
    # Line 3: Random initialization
    x_current = generate_schedule(instance)
    
    # Line 4: Initial evaluation and initialize {P_t}
    P_t, f_current = peak_load_computation(x_current, instance)
    initial_peak = f_current
    
    # Line 5: Initialize best solution, temperature, iteration counter
    x_best = x_current.copy()
    f_best = f_current
    theta = T_0
    k = 0
    
    history = [f_current]
    
    # Line 6: Main loop
    while theta > T_min and k < N:
        # Line 7: Epoch loop
        for _ in range(L):
            # Line 8: Generate neighbor via partial perturbation
            x_neighbor = perturb_partial_slot_reassignment(x_current, instance, alpha_p)
            
            # Line 9: Incremental evaluation (recompute for simplicity, or implement incremental)
            # Note: True incremental would update only affected slots
            _, f_neighbor = peak_load_computation(x_neighbor, instance)
            delta_f = f_neighbor - f_current
            
            # Line 10: Random uniform sample
            u = np.random.rand()
            
            # Lines 11-12: Acceptance criterion
            if delta_f < 0 or u < np.exp(-delta_f / theta):
                x_current = x_neighbor.copy()
                f_current = f_neighbor
                # Line 12: Update {P_t} (handled implicitly next iteration)
            
            # Lines 14-15: Update best
            if f_current < f_best:
                x_best = x_current.copy()
                f_best = f_current
            
            history.append(f_best)
            
            # Line 17: Increment counter
            k += 1
            
            # Lines 18-19: Check iteration limit
            if k >= N:
                break
        
        # Line 21: Cool down
        theta = alpha_c * theta
    
    # Determine status
    status = 1 if f_best <= used_P_max else 0
    
    # Calculate improvement
    improvement = (initial_peak - f_best) / initial_peak * 100.0 if initial_peak > 0 else 0.0
    
    # Line 23: Return best solution
    return x_best, f_best, np.array(history), initial_peak, status, improvement


@njit
def hybrid_sa_greedy(instance: Tuple, 
                     T_0: float = 100.0, 
                     T_min: float = 0.1, 
                     alpha_c: float = 0.95, 
                     L: int = 100, 
                     N: int = 10000,
                     alpha_p: float = 0.3,
                     given_P_max: Optional[float] = None,
                     seed: Optional[int] = None) -> Tuple:
    """
    Hybrid Simulated Annealing with Greedy initialization.
    
    Initializes from greedy heuristic, then refines with SA.
    
    Args:
        instance: Problem instance
        T_0: Initial temperature (θ_0 in algorithm)
        T_min: Terminal temperature (θ_min)
        alpha_c: Cooling rate (α_c)
        L: Epoch length
        N: Maximum iterations
        alpha_p: Perturbation rate for partial slot reassignment
        given_P_max: Target peak power constraint
        seed: Random seed
        
    Returns:
        x_best: Best schedule found
        f_best: Best peak load
        history: Convergence history
        initial_peak: Initial peak load from greedy
        status: 1 if f_best <= given_P_max, 0 otherwise
        improvement: Improvement percentage
    """
    if seed is not None:
        np.random.seed(seed)
    
    partition, start_time, end_time, processing_time, power_requirement, n, m, T, P_max = instance
    
    used_P_max = given_P_max if given_P_max is not None else P_max
    
    # Line 3: GREEDY initialization (instead of random)
    x_current, initial_peak, _, _, _, _ = greedy_constructive_heuristic(instance, given_P_max, seed)
    
    # Line 4: Initial evaluation and initialize {P_t}
    P_t, f_current = peak_load_computation(x_current, instance)
    
    # Line 5: Initialize best solution, temperature, iteration counter
    x_best = x_current.copy()
    f_best = f_current
    theta = T_0
    k = 0
    
    history = [f_current]
    
    # Lines 6-22: Identical SA loop
    while theta > T_min and k < N:
        for _ in range(L):
            x_neighbor = perturb_partial_slot_reassignment(x_current, instance, alpha_p)
            _, f_neighbor = peak_load_computation(x_neighbor, instance)
            delta_f = f_neighbor - f_current
            u = np.random.rand()
            
            if delta_f < 0 or u < np.exp(-delta_f / theta):
                x_current = x_neighbor.copy()
                f_current = f_neighbor
            
            if f_current < f_best:
                x_best = x_current.copy()
                f_best = f_current
            
            history.append(f_best)
            k += 1
            
            if k >= N:
                break
        
        theta = alpha_c * theta
    
    status = 1 if f_best <= used_P_max else 0
    improvement = (initial_peak - f_best) / initial_peak * 100.0 if initial_peak > 0 else 0.0
    
    return x_best, f_best, np.array(history), initial_peak, status, improvement


@njit
def hybrid_sa_resampling(instance: Tuple, 
                         N_init: int = 10000,
                         T_0: float = 100.0, 
                         T_min: float = 0.1, 
                         alpha_c: float = 0.95, 
                         L: int = 100, 
                         N: int = 10000,
                         alpha_p: float = 0.3,
                         given_P_max: Optional[float] = 0.0,
                         alpha: float = 0.7,
                         seed: Optional[int] = None) -> Tuple:
    """
    Hybrid Simulated Annealing with Resampling initialization.
    
    Initializes from randomized resampling algorithm, then refines with SA.
    
    Args:
        instance: Problem instance
        N_init: Max iterations for resampling initialization
        T_0: Initial temperature (θ_0 in algorithm)
        T_min: Terminal temperature (θ_min)
        alpha_c: Cooling rate (α_c)
        L: Epoch length
        N: Maximum iterations for SA refinement
        alpha_p: Perturbation rate for partial slot reassignment
        given_P_max: Target peak power constraint
        seed: Random seed
        
    Returns:
        x_best: Best schedule found
        f_best: Best peak load
        history: Convergence history
        initial_peak: Initial peak load from resampling
        status: 1 if f_best <= given_P_max, 0 otherwise
        improvement: Improvement percentage
    """
    if seed is not None:
        np.random.seed(seed)
    
    partition, start_time, end_time, processing_time, power_requirement, n, m, T, P_max = instance
    
    used_P_max = given_P_max if given_P_max is not None else 0.0
    
    # Line 3: RESAMPLING initialization (instead of random)
    x_current, initial_peak, _, _, _, _ = moser_tardos_inspired_algorithm(
        instance, N=N_init, given_P_max=given_P_max, seed=seed
    )
    
    
    # Line 4: Initial evaluation and initialize {P_t}
    P_t, f_current = peak_load_computation(x_current, instance)
    
    # Line 5: Initialize best solution, temperature, iteration counter
    x_best = x_current.copy()
    f_best = f_current
    theta = T_0
    k = 0
    
    history = [f_current]
    
    # Lines 6-22: Identical SA loop
    while theta > T_min and k < N:
        for _ in range(L):
            x_neighbor = perturb_partial_slot_reassignment(x_current, instance, alpha_p)
            _, f_neighbor = peak_load_computation(x_neighbor, instance)
            delta_f = f_neighbor - f_current
            u = np.random.rand()
            
            if delta_f < 0 or u < np.exp(-delta_f / theta):
                x_current = x_neighbor.copy()
                f_current = f_neighbor
            
            if f_current < f_best:
                x_best = x_current.copy()
                f_best = f_current
            
            history.append(f_best)
            k += 1
            
            if k >= N:
                break
        
        theta = alpha_c * theta
    
    status = 1 if f_best <= used_P_max else 0
    improvement = (initial_peak - f_best) / initial_peak * 100.0 if initial_peak > 0 else 0.0
    
    return x_best, f_best, np.array(history), initial_peak, status, improvement


def hybrid_sa_lp(instance: Tuple, 
                 num_trials_lp: int = 50,
                 T_0: float = 100.0, 
                 T_min: float = 0.1, 
                 alpha_c: float = 0.95, 
                 L: int = 100, 
                 N: int = 10000,
                 alpha_p: float = 0.3,
                 given_P_max: Optional[float] = None,
                 seed: Optional[int] = None) -> Tuple:
    """
    Hybrid Simulated Annealing with LP-based rounding initialization.
    
    Initializes from LP-based randomized rounding, then refines with SA.
    
    Note: NOT decorated with @njit because LP solving uses scipy (not Numba-compatible).
    
    Args:
        instance: Problem instance
        num_trials_lp: Number of LP rounding trials for initialization
        T_0: Initial temperature (θ_0 in algorithm)
        T_min: Terminal temperature (θ_min)
        alpha_c: Cooling rate (α_c)
        L: Epoch length
        N: Maximum iterations for SA refinement
        alpha_p: Perturbation rate for partial slot reassignment
        given_P_max: Target peak power constraint
        seed: Random seed
        
    Returns:
        x_best: Best schedule found
        f_best: Best peak load
        history: Convergence history
        initial_peak: Initial peak load from LP rounding
        status: 1 if f_best <= given_P_max, 0 otherwise
        improvement: Improvement percentage
    """
    if seed is not None:
        np.random.seed(seed)
    
    partition, start_time, end_time, processing_time, power_requirement, n, m, T, P_max = instance
    
    used_P_max = given_P_max if given_P_max is not None else P_max
    
    # Line 3: LP-BASED ROUNDING initialization (instead of random)
    x_current, initial_peak, _, _, _, _ = lp_based_rounding_algorithm(
        instance, num_trials=num_trials_lp, given_P_max=given_P_max, seed=seed
    )
    
    # Line 4: Initial evaluation and initialize {P_t}
    P_t, f_current = peak_load_computation(x_current, instance)
    
    # Line 5: Initialize best solution, temperature, iteration counter
    x_best = x_current.copy()
    f_best = f_current
    theta = T_0
    k = 0
    
    history = [f_current]
    
    # Lines 6-22: Identical SA loop
    while theta > T_min and k < N:
        for _ in range(L):
            x_neighbor = perturb_partial_slot_reassignment(x_current, instance, alpha_p)
            _, f_neighbor = peak_load_computation(x_neighbor, instance)
            delta_f = f_neighbor - f_current
            u = np.random.rand()
            
            if delta_f < 0 or u < np.exp(-delta_f / theta):
                x_current = x_neighbor.copy()
                f_current = f_neighbor
            
            if f_current < f_best:
                x_best = x_current.copy()
                f_best = f_current
            
            history.append(f_best)
            k += 1
            
            if k >= N:
                break
        
        theta = alpha_c * theta
    
    status = 1 if f_best <= used_P_max else 0
    improvement = (initial_peak - f_best) / initial_peak * 100.0 if initial_peak > 0 else 0.0
    
    return x_best, f_best, np.array(history), initial_peak, status, improvement


# ==============================================================================
# EXPERIMENTAL PROTOCOL (INSTANCES, EXACT SOLVER, TUNING, EVALUATION)
# ==============================================================================

def save_pickle(data: Any, filepath: Path) -> None:
    """Save data to pickle file."""
    with open(filepath, 'wb') as f:
        pickle.dump(data, f)
    print(f"✓ Saved: {filepath.name}")


def load_pickle(filepath: Path) -> Any:
    """Load data from pickle file."""
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def generate_instances_batch(num_instances: int,
                             instance_params: Dict,
                             seed: int = 42) -> List[Tuple]:
    """
    Generate multiple problem instances with varying parameters.

    Args:
        num_instances:   Number of instances per parameter configuration
        instance_params: Dictionary with equal-length lists:
                           'n'            : vehicle counts
                           'T'            : time horizons
                           'm' : charger counts
        seed:            Base random seed for reproducibility

    Returns:
        List of instances. Total = num_instances * len(instance_params['n'])

    Example:
        instance_params = {
            'n':            [20,  50,  100],
            'T':            [48,  96,  144],
            'm': [5,   10,  15 ],
        }
        instances = generate_instances_batch(5, instance_params, seed=42)
        # 15 instances total (5 per configuration)
    """
    np.random.seed(seed)
    random.seed(seed)

    n_list            = instance_params['n']
    T_list            = instance_params['T']
    m_list = instance_params['m']

    # Validate all lists have the same length
    lengths = [len(n_list), len(T_list), len(m_list)]
    if len(set(lengths)) != 1:
        raise ValueError(
            f"All parameter lists must have same length. "
            f"Got: n={len(n_list)}, T={len(T_list)}, "
            f"m={len(m_list)}"
        )

    num_configs      = len(n_list)
    instances        = []
    instance_counter = 0

    for config_idx in range(num_configs):
        n            = n_list[config_idx]
        T            = T_list[config_idx]
        m = m_list[config_idx]

        for _ in range(num_instances):
            # ── fix: pass the computed seed instead of None ──────────────────
            instance_seed = seed + instance_counter
            instance      = generate_instance(n=n, T=T,
                                              m=m,
                                              seed=instance_seed)
            instances.append(instance)
            instance_counter += 1

    print(f"✓ Generated {len(instances)} instances total: "
          f"{num_configs} configurations × {num_instances} instances each")
    return instances


def run_exact_solver_all_instances(instances: List[Tuple],
                                   time_limit: float = 1800.0) -> Dict:
    """Run exact MILP solver on all instances."""
    total_instances = len(instances)
    print(f"  ├─ {total_instances} instances  (time_limit={time_limit}s per instance, "
          f"worst-case {total_instances * time_limit / 3600:.1f}h)")

    exact_results = {}
    solver_start  = time.time()

    for inst_id, instance in enumerate(instances):
        n_val = instance[5] if isinstance(instance, (list, tuple)) else '?'
        try:
            t0 = time.time()
            x_sol, optimal_value, stats_dict = solve_with_milp(
                instance, time_limit=time_limit, verbose=False
            )
            exec_time = time.time() - t0

            exact_results[inst_id] = {
                'solution':       x_sol,
                'peak_load':      optimal_value,
                'execution_time': exec_time,
                'status':         stats_dict['status'],
                'solver_stats':   stats_dict
            }

            # ── per-instance progress line ───────────────────────────────────
            elapsed      = time.time() - solver_start
            avg_per_inst = elapsed / (inst_id + 1)
            eta_s        = avg_per_inst * (total_instances - inst_id - 1)
            eta_str      = (f"{int(eta_s//3600)}h{int((eta_s%3600)//60)}m"
                            if eta_s >= 3600 else f"{int(eta_s//60)}m{int(eta_s%60)}s")
            print(f"  [{inst_id+1:>{len(str(total_instances))}}/{total_instances}]  "
                  f"peak={optimal_value:.2f}  t={exec_time:.1f}s  ETA: {eta_str}")


        except Exception as e:
            print(f"  ⚠️  MILP failed on instance {inst_id} (n={n_val}): {e}")
            exact_results[inst_id] = {
                'solution':       None,
                'peak_load':      np.inf,
                'execution_time': time_limit,
                'status':         'failed',
                'solver_stats':   {}
            }

    # ── final summary ────────────────────────────────────────────────────────
    total_elapsed = time.time() - solver_start
    n_optimal     = sum(1 for r in exact_results.values() if r['status'] == 'optimal')
    n_feasible    = sum(1 for r in exact_results.values() if r['status'] == 'feasible')
    n_failed      = sum(1 for r in exact_results.values() if r['status'] in ('failed', 'infeasible'))
    print(f"  ✓ Done in {total_elapsed/60:.1f} min  —  "
          f"optimal: {n_optimal}  feasible: {n_feasible}  failed: {n_failed}")

    return exact_results


def tune_algorithm(algorithm_name: str,
                   algorithm_func: Callable,
                   instances: List[Tuple],
                   param_grid: Dict,
                   n_trials: int,
                   exact_results: Dict,
                   seed: int = 42) -> Tuple[Dict, Dict]:
    """Perform grid search hyperparameter tuning."""
    param_names        = list(param_grid.keys())
    param_values       = list(param_grid.values())
    param_combinations = list(product(*param_values))

    total_combos = len(param_combinations)
    total_runs   = total_combos * len(instances) * n_trials
    print(f"  ├─ {total_combos} combos × {len(instances)} instances × {n_trials} trials "
          f"= {total_runs} runs")

    tuning_results = []
    failed_count   = 0
    combo_start    = time.time()

    for combo_idx, param_combo in enumerate(param_combinations, 1):
        params      = dict(zip(param_names, param_combo))
        combo_gaps  = []
        combo_times = []

        for inst_id, instance in enumerate(instances):
            optimal_value = exact_results[inst_id]['peak_load']

            for trial in range(n_trials):
                trial_seed = seed + inst_id * 1000 + trial
                try:
                    t0 = time.time()
                    result = algorithm_func(instance, **params, seed=trial_seed)
                    x, peak_load, history, initial_peak, status, improvement = result
                    exec_time = time.time() - t0

                    gap = (((peak_load - optimal_value) / optimal_value) * 100.0
                           if 0 < optimal_value < np.inf
                           else (0.0 if peak_load == optimal_value else np.inf))

                    tuning_results.append({
                        'params':         params.copy(),
                        'params_str':     str(params),
                        'instance_id':    inst_id,
                        'trial':          trial,
                        'peak_load':      peak_load,
                        'gap':            gap,
                        'execution_time': exec_time
                    })
                    combo_gaps.append(gap)
                    combo_times.append(exec_time)

                except Exception as e:
                    failed_count += 1
                    if failed_count <= 3:
                        print(f"  ⚠️  {algorithm_name} failed: instance={inst_id}, "
                              f"trial={trial}, params={params}, error={str(e)[:80]}")
                    tuning_results.append({
                        'params':         params.copy(),
                        'params_str':     str(params),
                        'instance_id':    inst_id,
                        'trial':          trial,
                        'peak_load':      np.inf,
                        'gap':            np.inf,
                        'execution_time': 0.0
                    })

        # ── per-combo progress line ──────────────────────────────────────────
        elapsed     = time.time() - combo_start
        avg_per_combo = elapsed / combo_idx
        eta_s       = avg_per_combo * (total_combos - combo_idx)
        eta_str     = (f"{int(eta_s//3600)}h{int((eta_s%3600)//60)}m"
                       if eta_s >= 3600 else f"{int(eta_s//60)}m{int(eta_s%60)}s")
        mean_gap    = np.mean([g for g in combo_gaps if g < np.inf]) \
                      if any(g < np.inf for g in combo_gaps) else np.inf
        mean_t      = np.mean(combo_times) if combo_times else 0.0
        print(f"  [{combo_idx:>{len(str(total_combos))}}/{total_combos}] "
              f"gap={mean_gap:6.2f}%  t={mean_t:.3f}s  ETA: {eta_str}  "
              f"params={params}")

    if failed_count > 0:
        print(f"  ⚠️  {algorithm_name}: {failed_count} total failures during tuning")

    df_tuning  = pd.DataFrame(tuning_results)
    df_summary = (df_tuning.groupby('params_str')
                            .agg(mean_gap=('gap', 'mean'),
                                 mean_time=('execution_time', 'mean'))
                            .reset_index())

    if df_summary.empty:
        print(f"  ❌ All parameter combinations failed for {algorithm_name}")
        return None, {
            'algorithm_name': algorithm_name,
            'param_grid':     param_grid,
            'best_params':    None,
            'all_results':    tuning_results,
            'summary':        [],
            'error':          'All combinations failed'
        }

    df_valid = df_summary[df_summary['mean_gap'] < np.inf]

    if df_valid.empty:
        print(f"  ⚠️  All valid runs failed for {algorithm_name}, using first params")
        best_row = df_summary.iloc[0]
    else:
        best_row = (df_valid.sort_values(['mean_gap', 'mean_time'],
                                          ascending=[True, True])
                             .iloc[0])

    best_params_str = best_row['params_str']
    best_mean_gap   = best_row['mean_gap']
    best_mean_time  = best_row['mean_time']

    best_params = next(
        (r['params'].copy() for r in tuning_results
         if r['params_str'] == best_params_str),
        dict(zip(param_names, param_combinations[0]))
    )

    total_elapsed = time.time() - combo_start
    print(f"  ✓ Done in {total_elapsed/60:.1f} min  —  "
          f"best_params={best_params}  "
          f"(mean_gap={best_mean_gap:.2f}%, mean_time={best_mean_time:.4f}s)")

    return best_params, {
        'algorithm_name': algorithm_name,
        'param_grid':     param_grid,
        'best_params':    best_params,
        'all_results':    tuning_results,
        'summary':        df_summary.to_dict('records')
    }


def evaluate_algorithm_all_instances(algorithm_name: str,
                                     algorithm_func: Callable,
                                     instances: List[Tuple],
                                     params: Dict,
                                     num_executions: int,
                                     exact_results: Dict,
                                     seed: int = 42) -> Dict:
    """Evaluate an algorithm on all instances with best parameters."""
    total_instances = len(instances)
    print(f"  ├─ {total_instances} instances × {num_executions} runs "
          f"= {total_instances * num_executions} total runs")

    results    = []
    eval_start = time.time()

    for inst_id, instance in enumerate(instances):
        optimal_value = exact_results[inst_id]['peak_load']
        inst_gaps     = []
        inst_times    = []

        for run in range(num_executions):
            run_seed = seed + inst_id * 1000 + run
            try:
                t0 = time.time()
                x, peak_load, history, initial_peak, status, improvement = \
                    algorithm_func(instance, **params, seed=run_seed)
                exec_time = time.time() - t0

                gap = (((peak_load - optimal_value) / optimal_value) * 100.0
                       if 0 < optimal_value < np.inf
                       else (0.0 if peak_load == optimal_value else np.inf))

                results.append({
                    'instance_id':         inst_id,
                    'run':                 run,
                    'x':                   x,            # ← solution schedule
                    'peak_load':           peak_load,
                    'gap':                 gap,
                    'execution_time':      exec_time,
                    'convergence_history': history
                })
                inst_gaps.append(gap)
                inst_times.append(exec_time)

            except Exception as e:
                print(f"  ⚠️  {algorithm_name} failed: instance={inst_id}, "
                      f"run={run}, error={str(e)[:80]}")
                results.append({
                    'instance_id':         inst_id,
                    'run':                 run,
                    'x':                   None,         # ← pas de solution
                    'peak_load':           np.inf,
                    'gap':                 np.inf,
                    'execution_time':      0.0,
                    'convergence_history': np.array([])
                })

        # ── per-instance progress line ───────────────────────────────────────
        elapsed       = time.time() - eval_start
        avg_per_inst  = elapsed / (inst_id + 1)
        eta_s         = avg_per_inst * (total_instances - inst_id - 1)
        eta_str       = (f"{int(eta_s//3600)}h{int((eta_s%3600)//60)}m"
                         if eta_s >= 3600 else f"{int(eta_s//60)}m{int(eta_s%60)}s")
        mean_gap      = np.mean([g for g in inst_gaps if g < np.inf]) \
                        if any(g < np.inf for g in inst_gaps) else np.inf
        mean_t        = np.mean(inst_times) if inst_times else 0.0
        n_val         = instance[5] if isinstance(instance, (list, tuple)) else '?'
        print(f"  [inst {inst_id+1:>{len(str(total_instances))}}/{total_instances}  "
              f"n={n_val}]  "
              f"gap={mean_gap:6.2f}%  t={mean_t:.3f}s  ETA: {eta_str}")

    total_elapsed = time.time() - eval_start
    all_gaps      = [r['gap'] for r in results if r['gap'] < np.inf]
    overall_gap   = np.mean(all_gaps) if all_gaps else np.inf
    print(f"  ✓ Done in {total_elapsed/60:.1f} min  —  "
          f"overall mean_gap={overall_gap:.2f}%")

    return {
        'algorithm_name': algorithm_name,
        'params':         params,
        'results':        results
    }


# ==============================================================================
# CONCENTRATION BOUNDS (LLL-HOEFFDING AND LLL-BERNSTEIN)
# ==============================================================================

def _compute_d(s: np.ndarray, e: np.ndarray, n: int, T: int) -> int:
    """
    d = max_{t in [T]} |{ t\'≠t : I(t) ∩ I(t\') ≠ ∅ }|

    I(t) = { i : s[i]-1 ≤ t ≤ e[i]-1 }  (0-indexed slots)

    Efficient version:
      For each t, the neighbour set is the union of all windows of EVs in I(t),
      minus t itself.  We compute this without nested Python loops by building
      per-slot availability once, then computing window-union sizes.
    """
    # avail[t] = list of EV indices available at slot t (0-indexed)
    avail: List[List[int]] = [[] for _ in range(T)]
    for i in range(n):
        for t in range(int(s[i]) - 1, int(e[i])):
            avail[t].append(i)

    d = 0
    for t in range(T):
        if not avail[t]:
            continue
        # Union of the window of every EV present at t, excluding t itself
        neighbours: set = set()
        for i in avail[t]:
            for t2 in range(int(s[i]) - 1, int(e[i])):
                if t2 != t:
                    neighbours.add(t2)
        if len(neighbours) > d:
            d = len(neighbours)
    return d


def _estimate_alpha(schedules: List[np.ndarray], n: int, T: int) -> np.ndarray:
    """
    α̂_{i,t} = (1/R) Σ_{r=1}^{R} x_{i,t}^{(r)}

    Parameters
    ----------
    schedules : list of R  (n×T) int32 numpy arrays  (None entries skipped)
    n, T      : instance dimensions

    Returns
    -------
    alpha : (n, T) float64 array  with values in [0, 1]
    """
    acc = np.zeros((n, T), dtype=np.float64)
    R   = 0
    for X in schedules:
        if X is not None:
            acc += np.asarray(X, dtype=np.float64)
            R   += 1
    if R == 0:
        raise ValueError("No valid schedules found (all x are None).")
    return acc / R


def compute_ulh_ulb(
    instance: Tuple,
    algo_pkl_path: str,
    inst_id: int,
    verbose: bool = True
) -> Tuple[float, float, Dict]:
    """
    Compute the LLL-Hoeffding (ULH) and LLL-Bernstein (ULB) upper bounds
    on the optimal peak load P* for a given instance, using the R schedules
    stored in a results pkl file.

    Bounds (from paper):
    ─────────────────────────────────────────────────────────────────────
    ULH = max_t Σ_{i∈I(t)} w_i α_{i,t}
           + √(Σ_i w_i²) · √(ln √(ed))

    ULB = max_t Σ_i w_i α_{i,t}
           + (w_max · ln(ed) / 3) · (1 + √(1 + 18/ln(ed) · V))

    where  V  = max_t Σ_i (w_i/w_max)² · α_{i,t}·(1−α_{i,t})
           d  = max_t |{t'≠t : I(t)∩I(t')≠∅}|   (dependency degree)
           e  = math.e  (Euler's number)
    ─────────────────────────────────────────────────────────────────────

    Parameters
    ----------
    instance      : problem instance tuple
                    (partition, s, e, p, w, n, m, T, P_max)
                    s, e are 1-indexed; x uses 0-indexed slots.
    algo_pkl_path : path to  results_<AlgoName>.pkl
                    must contain  data['results'][r]['x']  (n×T int32).
    inst_id       : instance index to process  (matches 'instance_id' in pkl)
    verbose       : print a one-line summary

    Returns
    -------
    ULH     : float
    ULB     : float
    details : dict  with all intermediate quantities
    """
    # ── unpack instance ───────────────────────────────────────────────────────
    _, s, e, p, w, n, m, T, P_max = instance
    n   = int(n);   T = int(T)
    s   = np.asarray(s, dtype=np.int32)
    e   = np.asarray(e, dtype=np.int32)
    w   = np.asarray(w, dtype=np.float64)
    wmax    = float(w.max())
    sum_wi2 = float(np.dot(w, w))

    # ── load pkl and collect schedules for this instance ─────────────────────
    with open(algo_pkl_path, 'rb') as f:
        data = pickle.load(f)

    runs      = [r for r in data['results'] if r['instance_id'] == inst_id]
    schedules = [r.get('x') for r in runs]          # may contain None (failed runs)
    R_total   = len(runs)
    R_valid   = sum(1 for x in schedules if x is not None)

    if R_valid == 0:
        raise ValueError(
            f"No valid x matrices found for inst_id={inst_id} "
            f"in {algo_pkl_path}.\n"
            f"Make sure evaluate_algorithm_all_instances saves 'x' in results."
        )

    # ── Step 1: estimate α̂_{i,t} ─────────────────────────────────────────────
    alpha = _estimate_alpha(schedules, n, T)   # shape (n, T)

    # ── Step 2: E[S_t] = Σ_i w_i · α_{i,t}  and baseline ────────────────────
    E_St     = (w[:, None] * alpha).sum(axis=0)   # (T,)
    baseline = float(E_St.max())

    # ── Step 3: Bernstein variance term V ─────────────────────────────────────
    # V = max_t Σ_i (w_i/w_max)² · α_{i,t}·(1−α_{i,t})
    V_t   = ((w[:, None] / wmax) ** 2 * alpha * (1.0 - alpha)).sum(axis=0)  # (T,)
    V     = float(V_t.max())

    # ── Step 4: dependency degree d ───────────────────────────────────────────
    d = _compute_d(s, e, n, T)

    # ── Step 5: shared constant  c = ln(e·d) ──────────────────────────────────
    c = math.log(math.e * max(d, 1))   # ln(e·d)

    # ── Step 6: ULH  (Hoeffding) ──────────────────────────────────────────────
    # δ_H = √(Σwi²) · √(ln√(ed))  =  √(Σwi² · c/2)
    delta_H = math.sqrt(sum_wi2 * c / 2.0)
    ULH     = baseline + delta_H

    # ── Step 7: ULB  (Bernstein) ──────────────────────────────────────────────
    # δ_B = (w_max·c/3) · (1 + √(1 + 18·V/c))
    delta_B = (wmax * c / 3.0) * (1.0 + math.sqrt(max(0.0, 1.0 + 18.0 * V / c)))
    ULB     = baseline + delta_B

    # ── Output ────────────────────────────────────────────────────────────────
    details = {
        'inst_id':   inst_id,
        'algo':      data.get('algorithm_name', 'unknown'),
        'R_total':   R_total,
        'R_valid':   R_valid,
        'd':         d,
        'c_ln_ed':   round(c, 6),
        'wmax':      round(wmax, 4),
        'sum_wi2':   round(sum_wi2, 4),
        'V':         round(V, 6),
        'baseline':  round(baseline, 4),
        'delta_H':   round(delta_H, 4),
        'delta_B':   round(delta_B, 4),
        'ULH':       round(ULH, 4),
        'ULB':       round(ULB, 4),
        'alpha':     alpha,            # (n×T) for downstream use
    }

    if verbose:
        algo  = details['algo']
        print(f"  [{algo} | inst {inst_id}]  "
              f"R={R_valid}/{R_total}  d={d}  "
              f"baseline={baseline:.3f}  "
              f"ULH={ULH:.3f}  ULB={ULB:.3f}")

    return round(ULH, 4), round(ULB, 4), details


def compute_ulh_ulb_all(
    instances: List[Tuple],
    algo_pkl_path: str,
    verbose: bool = True
) -> List[Dict]:
    """
    Run compute_ulh_ulb for every instance in the list.

    Returns a list of detail dicts (one per instance), each containing
    'ULH', 'ULB', 'alpha', and all intermediate quantities.
    Failed instances are recorded with ULH=ULB=None and an 'error' key.
    """
    results = []
    for inst_id, instance in enumerate(instances):
        try:
            ulh, ulb, det = compute_ulh_ulb(
                instance, algo_pkl_path, inst_id, verbose=verbose)
            results.append(det)
        except Exception as exc:
            results.append({
                'inst_id': inst_id, 'ULH': None, 'ULB': None,
                'error': str(exc)
            })
            if verbose:
                print(f"  ⚠  inst {inst_id}: {exc}")
    return results
