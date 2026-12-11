# AnnexeA: the Peak Power Minimization Scheduling Problem (PPMSP)

Appendix A of the thesis: the preemptive PPMSP, its a priori bounds
(LLL-Hoeffding and LLL-Bernstein) and seven solution methods, GH (Greedy
Heuristic), RR (Randomized Resampling), LPR (LP-Based Rounding), SA (Simulated
Annealing), HSG, HSR and HSL (Hybrid SA-Greedy, SA-Resampling and SA-LP),
compared with Gurobi on 40 synthetic instances (section "Summary of
Computational Results").

```
AnnexeA/
├── ppmsp.py              instances, Gurobi MILP, the seven methods, protocol functions, bounds
├── experiment.py         the protocol of the appendix -> results/
├── report.py             the figures, tables and quoted values of the appendix -> report/
├── thesis_results/       the run reported in the thesis
│   ├── exact.csv         Gurobi per instance: peak load (two runs, see below), time, status (1 optimal, 0 time limit)
│   ├── runs.csv.gz       the 28,000 runs (7 methods x 40 instances x 100): peak load, gap (%), time (s)
│   ├── bounds.csv        LLL-Hoeffding (ULH) and LLL-Bernstein (ULB) bounds, 280 method-instance pairs
│   └── params.json       tuned parameters of the seven methods
├── run_report.bat        python report.py
├── run_experiment.bat    python experiment.py, then the report of its results
└── requirements.txt
```

## The figures and tables of the appendix

```
python report.py
```

builds, from `thesis_results/`, in `report/`:

| File | In Appendix A |
|---|---|
| `appA_gap_leading.pdf` | Figure "PPMSP: optimality gap, execution time and bound tightness", panel (a) |
| `appA_gap_trailing.pdf` | same figure, panel (b) |
| `appA_time.pdf` | same figure, panel (c) |
| `appA_bounds.pdf` | same figure, panel (d) |
| `table_summary.csv` | Table "Mean optimality gap and mean execution time over the 40 instances, and Friedman average rank" |
| `table_wilcoxon.csv` | Table "Holm-adjusted p-values of the pairwise Wilcoxon signed-rank tests" |
| `numbers.txt` | every other value quoted in the section (and both tables in text form) |

From `thesis_results/` every value is the one of the appendix:

| Method | Mean gap (%) | Mean time (s) | Average rank |
|---|---|---|---|
| HSR | 10.91 | 0.136 | 1.450 |
| RR | 11.57 | 0.093 | 2.125 |
| HSG | 13.91 | 0.141 | 3.125 |
| GH | 16.88 | 0.0006 | 4.250 |
| HSL | 22.92 | 0.753 | 5.475 |
| LPR | 23.62 | 3.035 | 5.625 |
| SA | 24.66 | 0.094 | 5.950 |

Friedman test chi2_F = 169.88, p = 4.78e-34; 19 of the 21 Holm-adjusted pairwise
Wilcoxon tests significant (LPR vs HSL p = 0.955, LPR vs SA p = 0.482); Gurobi
optimal on 18 of the 40 instances; LLL-Bernstein strictly tighter than
LLL-Hoeffding in 271 of 280 method-instance pairs; mean LLL-Bernstein ratio 4.06
(n = 20) down to 2.06 (n = 200), 1.76 with the marginals of LPR.

Statistics: per-instance values are means over the 100 runs; the mean gap of a
method is the mean of its per-instance mean gaps rounded to 2 decimals; the
Friedman test and the average ranks (rank 1 = lowest mean gap) use the
per-instance mean gaps; the pairwise Wilcoxon signed-rank tests (scipy defaults)
use the per-instance mean gaps rounded to 2 decimals, with the Holm step-down
correction over the 21 pairs (alpha = 0.05).

## Running the protocol

```
python experiment.py
python report.py --results results --out results/report
```

`experiment.py` runs the protocol of the appendix: the 40 instances (five per
configuration (n, T) in {(20,48), (30,48), (40,72), (50,72), (75,96), (100,96),
(150,120), (200,120)}, m = ceil(n/3), seed 2561), Gurobi on every instance
(30-minute limit; reference of the optimality gaps), the grid-search tuning of
every method (5 trials per instance and parameter set), 100 runs per method and
instance with the tuned parameters, and the bounds of every method and instance
from the charging marginals of its 100 runs. It writes to `results/` the same
files as `thesis_results/`, plus the instances, the tuning tables and the raw
runs (`raw/`, schedules included, needed by the bounds).

The full protocol takes days (Gurobi stops at the time limit on 22 instances,
and the grid of HSL has 729 parameter sets). With the Gurobi reference and the
tuned parameters of the thesis, only the runs and the bounds are computed:

```
python experiment.py --exact-from thesis_results/exact.csv --params-from thesis_results/params.json --thesis-gaps
```

`--methods GH RR ...` restricts the run to some of the seven methods.

**Gurobi references of the thesis.** Gurobi was run twice on the 40 instances.
The runs of GH, RR, LPR, SA, HSG and HSR, made before the second Gurobi run,
have their gaps computed against the first one (`thesis_results/exact.csv`,
column `peak_load_earlier`); those of HSL, made after it, against the second
one (column `peak_load`). The two runs agree on the 18 instances solved to
optimality (up to the last bits of the floating-point values) and differ on 19
of the 22 instances stopped at the time limit, where the second run found
better incumbents. The second run is the reference of everything else: the
status of every instance, and `f_star` of the bounds (the best peak load of
Gurobi and of all the runs). `--thesis-gaps` computes the gaps in the same way,
which reproduces every gap of the thesis bit for bit; without it, the gaps of
every method are computed against `peak_load`, and a full run of the protocol
(a single Gurobi run) computes them against its own Gurobi values.

**Reproducibility.** The instances and the runs of GH, RR, SA, HSG and HSR are
reproduced exactly: with the Gurobi references, the parameters and
`--thesis-gaps` of the thesis, every peak load and gap of these five methods
equals the value in `thesis_results/runs.csv.gz`. LPR and HSL draw their repair slots inside a
Numba-compiled function (`weighted_sample_slots`), whose random generator
`np.random.seed` does not reach, so their runs of the thesis cannot be replayed
bit for bit; `experiment.py` also seeds Numba's generator with the run seed, so
that a new run of LPR and HSL is repeatable. Times depend on the machine, and so
may the incumbents of Gurobi on the instances where it reaches the time limit.
The table and figures of the appendix are therefore built from
`thesis_results/`.

Requirements: Python 3.10 or later with the packages of `requirements.txt`, and
Gurobi with a licence (`experiment.py` only; `report.py` needs no solver).
