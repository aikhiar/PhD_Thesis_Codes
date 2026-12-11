# AnnexeD: the residue-graph algorithm against Gurobi

Appendix D of the thesis: multi-objective EV charging scheduling with
heterogeneous power-level chargers. The appendix has two experiments.

1. **The metaheuristics** (MOCS, NSGA-II, NSGA-III, MOPSO, MOGWO) on the 20
   instances: run by `Frameworks/methods_comparison`
   (`problems/problem_appendix_d.py`, model in `problems/appendix_d/`).
2. **The exact algorithm of the energy-overshoot subproblem** (Problem PD)
   against Gurobi: this folder.

```
AnnexeD/
├── dp_vs_gurobi.py     the benchmark: 1200 synthetic instances, residue graph and Gurobi
├── run.bat             runs it -> results/
├── thesis_results/
│   └── dp_gurobi_per_instance.csv   the run reported in Appendix D (times of the thesis machine)
└── requirements.txt    numpy and gurobipy
```

The residue-graph algorithm (BuildResidueTable and SolvePD) is implemented in
`dp_vs_gurobi.py` independently of the model of the metaheuristic study, and
checked first against a brute-force dynamic program. The 1200 instances are
four classes of 300 by number N of power levels: small N in {2,3}, medium
N in {4,5,6}, moderate N in {7,8,9}, large N in {10,12,15}.

```
run.bat
```

writes to `results/` (or to the folder given by `--out` of `dp_vs_gurobi.py`):

| File | Content |
|---|---|
| `dp_gurobi_per_instance.csv` | one row per instance: power levels, target, value and time of both methods, Gurobi status |
| `dp_gurobi_table.csv` | the table of Appendix D: per class, mean (std) of the times in ms and the speed-up |

The script also prints the number of instances on which both methods return
the same value and on which Gurobi proves optimality (all 1200). The
instances and the values are reproduced exactly; the times depend on the
machine, so run nothing else meanwhile.

The table of Appendix D is rebuilt exactly, without solving anything, from the
per-instance file of the run of the thesis:

```
python dp_vs_gurobi.py --table-from thesis_results/dp_gurobi_per_instance.csv
```

| Class (N) | Residue graph (ms) | Gurobi (ms) | Speed-up |
|---|---|---|---|
| Small (N in {2,3}) | 0.16 (0.11) | 10.31 (7.53) | 65x |
| Medium (N in {4,5,6}) | 0.20 (0.13) | 14.31 (7.78) | 72x |
| Moderate (N in {7,8,9}) | 0.23 (0.14) | 20.47 (13.90) | 88x |
| Large (N in {10,12,15}) | 0.21 (0.12) | 17.08 (8.34) | 82x |

A new run gives the same 1200 instances and optimal values (every column of the
per-instance file but the times is identical to the file of the thesis).

Requirements: Python with numpy and gurobipy (a Gurobi licence).
