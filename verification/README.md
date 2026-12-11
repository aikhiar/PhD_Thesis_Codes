# Verification of the repository

`verify_all.bat`, at the root of the repository, runs every experiment of the thesis in a toy
configuration, to show that every code runs without error on the machine. The numbers of the toy
runs mean nothing and are not to be compared with the manuscript. It also rebuilds, from the results
of the thesis shipped in the repository (`thesis_results/`), the tables, tests and quoted values of
Appendices A to D, and checks them against the values of the manuscript; and it replays runs of
Appendix A, which must equal those of the thesis bit for bit.

## Running it

Double-click `verify_all.bat`, or from a terminal at the root of the repository:

```bat
verify_all.bat
verify_all.bat --only "appendix d"
verify_all.bat --only "chapter 3,chapter 4"
```

`--only` runs the steps whose name contains one of the texts. On a laptop with 4 cores the whole
verification takes about one hour. Run nothing else on the machine meanwhile.

## What it checks, in order

1. **Environment**: Python, the packages of `requirements.txt`, cores, memory, disk, Gurobi licence.
   When a package is missing, the verification stops and prints the installation command.
2. **Files**: the key files are there, and every Python file compiles.
3. **Experiments**: `methods_comparison` (the eight studies, their duration estimate, the
   launcher, and the summaries of Appendices B, C and D from `thesis_results/`), `det_vs_stoch`
   (Chapters 2 to 6), `surrogate_trainer` (Chapters 5 and 6), then the studies of Chapters 5 and 6
   on the toy surrogates, `AnnexeD` (the table of the thesis from `thesis_results/`, and the
   benchmark on its 1200 instances) and `AnnexeA` (the figures, tables and values of the thesis from
   `thesis_results/`, and a replay of the runs of GH and RR).

A step passes only if its process ends with exit code 0, its log contains the expected success
message and no error. The toy scripts also check the report of each study: every output the
manuscript reports is there, and no other (for instance, no Nemenyi test, no violin plot, no gap
table; for Appendices B, C and D, only the figure and tables of their summary). A failing step prints the
problem and the end of its log, and the verification goes on with the next steps. Nothing is skipped
silently: without Gurobi, the steps that need it fail.

## Result

On screen and in `verification/VERIFICATION_REPORT.txt`; full logs in `verification/logs/`.

The toy outputs go to a `toy` folder of each framework (`experiments/toy`, `runs/toy`,
`results/toy*`); each verification first removes those of the previous one. Results of real runs are
never touched.

## Toy configuration

No file of the repository is changed: the toy settings are applied at run time by the scripts of
this folder.

| Script | Settings |
|---|---|
| `toy_methods_comparison.py` | through `run_all`, as `run_all.bat --only <study>` runs it, the toy sizes given as `RUN["overrides"]`: one instance per size class (real sizes 50 to 200), one run per tuning combination, two values per tuning parameter, 3 runs per instance, population 10 to 30, 8 generations, every physical core |
| `pilot_det_vs_stoch.py` | one instance per size class, one run per tuning combination, two values per parameter, population 20, 6 generations |
| `toy_surrogate.py` | 2 size classes, 3 instances per class, population 30, 8 generations, a search of 2 draws over 2 folds |
| AnnexeD | `dp_vs_gurobi.py` as it is (1200 instances, a few minutes), results in `results/toy` |
| `toy_annexe_a.py` | `experiment.py` with the Gurobi references, parameters and gaps of the thesis, on GH and RR, 2 runs per instance instead of 100; every peak load and gap must equal the thesis value |

The toy surrogates of Chapters 5 and 6 are copied into
`Frameworks/methods_comparison/problems/<chapter>/surrogate_models/` for this run only, to check the
chain from `surrogate_trainer` to `methods_comparison`; they are removed at the end. The surrogates
deployed there (those of the thesis, or yours) are set aside during the run and put back afterwards.

## Not run in full

- `AnnexeA/experiment.py`, full protocol (Gurobi on the 40 instances, tuning, 28,000 runs): days of
  computation; the verification replays the runs of GH and RR.
