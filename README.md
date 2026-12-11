# Electric Vehicle Charging Scheduling Under Uncertainty: code of the thesis

Code of the experiments of the PhD thesis of Aimen Khiar, *Electric Vehicle Charging Scheduling
Under Uncertainty: Stochastic Multi-Objective Models and Metaheuristic Solution Methods* (University
of Haute-Alsace, IRIMAS; CESI LINEACT). The repository holds the code and the input data, the
surrogates deployed in Chapters 5 and 6, and the per-instance results of the thesis from which the
figures and tables of the appendices are drawn (`thesis_results/` folders). Every experiment of the
thesis can be run again on your machine, from the training of the surrogates to the last statistical
test, and everything a run produces is written under the framework that runs it.

```
PhD_Thesis_Codes
├── README.md                this file
├── LICENSE                  MIT License
├── CITATION.cff             how to cite the thesis
├── requirements.txt         every package, with the tested versions
├── verify_all.bat           end-to-end check of the repository, in toy configuration
├── verification/            the scripts of verify_all.bat
├── Frameworks
│   ├── methods_comparison   comparison of the metaheuristics, every study of the thesis
│   │   └── problems         chapter2 to chapter6, appendix_b, appendix_c, appendix_d
│   ├── det_vs_stoch         deterministic versus stochastic planning
│   │   └── problems         chapter2 to chapter6
│   └── surrogate_trainer    surrogate models of the two surrogate-assisted chapters
│       └── problems         chapter5, chapter6
├── AnnexeA                  Appendix A: the PPMSP, its seven methods and their bounds
└── AnnexeD                  Appendix D: residue-graph algorithm versus Gurobi
```

## Where each part of the manuscript is

| Manuscript | Metaheuristics (`methods_comparison`) | Det. vs stoch. (`det_vs_stoch`) | Surrogates (`surrogate_trainer`) | Own folder |
|---|---|---|---|---|
| Chapter 2 | `chapter2` | `chapter2` | | |
| Chapter 3 | `chapter3` | `chapter3` | | |
| Chapter 4 | `chapter4` | `chapter4` | | |
| Chapter 5 | `chapter5` | `chapter5` | `chapter5` | |
| Chapter 6 | `chapter6` | `chapter6` | `chapter6` | |
| Appendix A | | | | `AnnexeA` |
| Appendix B | `appendix_b` | | | |
| Appendix C | `appendix_c` | | | |
| Appendix D | `appendix_d` | | | `AnnexeD` |

Every study is one binding file and one folder, `problems/problem_<study>.py` and
`problems/<study>/` (`model.py`, `parameters.py`, the ACN-Data sessions). The folder of a study is
identical in every framework that uses it; in `methods_comparison`, Chapters 5 and 6 also have a
`surrogate_models/` folder, which holds the surrogates deployed for the thesis.

Each framework writes the analyses that the manuscript reports for the study, and no other: the
statistical tests, tables and figures of each chapter are set in its binding. For Appendices B, C
and D, `methods_comparison` writes the figure, tables and quoted values of their "Summary of
Computational Results"; `python appendix_summary.py <study>` builds them from the results of the
thesis (`Frameworks/methods_comparison/thesis_results/`).

| Manuscript | Rebuilt from the results of the thesis by |
|---|---|
| Appendix A, Summary of Computational Results | `AnnexeA`: `python report.py` |
| Appendices B and C, Summary of Computational Results | `Frameworks/methods_comparison`: `python appendix_summary.py appendix_b` (or `appendix_c`) |
| Appendix D, Summary of Computational Results | `Frameworks/methods_comparison`: `python appendix_summary.py appendix_d`; `AnnexeD`: `python dp_vs_gurobi.py --table-from thesis_results/dp_gurobi_per_instance.csv` |

## Getting started

```bash
python -m pip install -r requirements.txt
```

On Windows, clone the repository into a short path, for instance `C:\repos\PhD_Thesis_Codes`: its
deepest file lies 107 characters below the root, and Windows limits paths to 260 characters unless
long paths are enabled.

Gurobi with a licence is needed for the runs of `AnnexeA` (`experiment.py`) and `AnnexeD`
(`dp_vs_gurobi.py`); without it, the rest works.

The frameworks install any missing package with pip at start-up. Set `NO_AUTO_INSTALL=1` to make
them stop with the list of what is missing instead.

## Checking the installation

```bat
verify_all.bat
```

It runs every experiment of the thesis in a toy configuration (a few small instances, short runs) and
reports, step by step, whether each one runs and writes the outputs of its chapter; the numbers of
these toy runs mean nothing. It also rebuilds the summaries of the appendices from `thesis_results/`
and checks them against the values of the manuscript. About one hour on a 4-core laptop; see
`verification/README.md`.

## Running the experiments, from A to Z

The steps below reproduce every experiment of the thesis, in any order. The three frameworks print
their expected duration on the machine with `--estimate`.

The runs are seeded: a new run of a study repeats the same instances, tuning and runs on any machine;
only the execution times depend on the machine. The studies of Chapters 5 and 6 search on the
surrogates deployed for the thesis, shipped in
`Frameworks/methods_comparison/problems/<study>/surrogate_models/`; steps 1 and 2 retrain and deploy
them, which is optional.

### 1. Train the surrogates of Chapters 5 and 6 (optional)

From `Frameworks/surrogate_trainer` (results in `runs/`):

```bash
python main.py --estimate
python main.py chapter5
python main.py chapter6
```

Each training generates the data (schedules of the metaheuristics, labelled by Monte Carlo), trains
and validates the seven candidate regressors, selects the deployed model of each objective by the
two-stage rule of the thesis (accuracy first, then scoring cost), and writes the reports of its
chapter. The selected models are exported to `runs/surrogate_<study>_<key>/surrogate_export/best_models/`
(the `.joblib` files and `model_card.json`).

The training is meant for a machine with many cores. On a 4-core laptop the data generation of
Chapter 5 takes about 4 hours, and the random forest search runs on one thread, an estimated 8 to 16
hours per objective.

### 2. Deploy them in the metaheuristics (optional)

Copy everything in each `best_models/` folder into
`Frameworks/methods_comparison/problems/<study>/surrogate_models/` (`chapter5` or `chapter6`), in
place of the surrogates of the thesis. The surrogate-assisted metaheuristics of that study then
search on these models, and the final fronts are re-evaluated by Monte Carlo. A retrained model may
not be bit-identical to the one of the thesis, and the runs on it may then differ slightly.

Any regressor trained on the same features can be plugged in the same way: retrain with other
settings, or another model, export it under the file names of `SURROGATE_FILES` in
`problems/<study>/parameters.py`, and copy it there. At start-up the study checks the number of
features and compares the library versions recorded in `model_card.json` with those installed.
Without deployed models, the study stops at start-up with the instruction to deploy them.

### 3. Compare the metaheuristics

From `Frameworks/methods_comparison` (protocol in `comparison_config.py`, results in `experiments/`):

```bat
run_all.bat --estimate
run_all.bat --only chapter2
run_all.bat
```

`run_all.bat` alone runs the eight studies (Chapters 2 to 6, Appendices B, C and D) one after the
other, resumes from its checkpoints when interrupted, and moves on to the next study if one fails.

### 4. Compare deterministic and stochastic planning

From `Frameworks/det_vs_stoch` (results in `runs/`), Chapters 2 to 6; no surrogate is needed:

```bash
python main.py --estimate
python main.py chapter2
python main.py
```

### 5. Appendices A and D

See `AnnexeA/README.md` and `AnnexeD/README.md`.

## Data

The bookings derive from the claimed sessions of ACN-Data (Z. J. Lee, T. Li and S. H. Low,
"ACN-Data: Analysis and applications of an open EV charging dataset", Proceedings of the Tenth ACM
International Conference on Future Energy Systems, 2019, https://ev.caltech.edu/dataset), stored as
`acn_sessions.pkl`.

## How to cite

A. Khiar, *Electric Vehicle Charging Scheduling Under Uncertainty: Stochastic Multi-Objective Models
and Metaheuristic Solution Methods*, PhD thesis, University of Haute-Alsace, 2026. GitHub shows this
reference under "Cite this repository" (`CITATION.cff`).

## License

The code is released under the MIT License (`LICENSE`), copyright (c) 2026 Aimen Khiar. The ACN-Data
sessions remain under the terms of ACN-Data, and Gurobi under its own licence.
