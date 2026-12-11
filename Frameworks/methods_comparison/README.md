# Comparison of the metaheuristics

Runs the comparisons of metaheuristics of the thesis: Chapters 2 to 6 and Appendices B, C and D.
For each study it generates the instances, tunes every method by grid search on every instance, runs
the evaluation, and writes the tables, statistical tests and figures that the manuscript reports, and
no other.

## The studies

| Study | Methods | Statistical tests |
|---|---|---|
| `chapter2` to `chapter4` | NSGA-II, NSGA-III, MOCS, MOPSO, MOGWO | Friedman, pairwise Wilcoxon (Bonferroni), Cliff's delta |
| `chapter5`, `chapter6` | NSGA-II, NSGA-III, MOCS, MOPSO, MOGWO, searching on the deployed surrogates | Friedman, pairwise Wilcoxon (Bonferroni), Cliff's delta |
| `appendix_b` | GA, PSO, GWO, CS | Friedman (objective and time), pairwise Wilcoxon (Bonferroni), Cliff's delta |
| `appendix_c`, `appendix_d` | NSGA-II, NSGA-III, MOCS, MOPSO, MOGWO | Friedman, pairwise Wilcoxon (Bonferroni), Cliff's delta |

The unit of every test is the instance, each method being summarised by its mean over the runs.

**Chapters 2 to 6** (`Results Analysis/` of the study): the hypervolume and the execution time per
instance (tables) and per size class (box plots), the rank heatmap of the hypervolume, the performance
profile of the execution time, the quality-time trade-off, the aggregated Pareto fronts and the
convergence curves of every instance, the IGD+, additive epsilon and spacing indicators (tables and
box plots), and the statistical tests.

**Appendices B, C and D** (`Results Analysis/Appendix Summary/`): the figure, tables and quoted
values of the "Summary of Computational Results" of the appendix, `appB_objective.pdf`,
`appC_hv.pdf` or `appD_hv.pdf`, `table_summary.csv`, `table_pairwise.csv` and `numbers.txt`
(`methods_comparison/analysis/appendix.py`), computed from the per-instance data of the study
(`Data/` folders and indicators). The same outputs are built from the results of the thesis, shipped
in `thesis_results/`, by

```bat
python appendix_summary.py appendix_b
python appendix_summary.py appendix_c
python appendix_summary.py appendix_d
```

(results in `appendix_summary/<study>/`; `--data "<Results Analysis folder>"` for those of a new run).
The comparison of the residue-graph algorithm of Appendix D with Gurobi is in `AnnexeD/`.

Outputs that the manuscript does not show can be switched on in `comparison_config.py`: the box plot
over all the instances, the violin plots per size class and the heatmap of the Wilcoxon p-values
(`CONFIG["figures"]`), the table of the gap to the best front (`CONFIG["report"]["gap_table"]`).

## Running it

```bat
run_all.bat                      every study, in the order of the manuscript
run_all.bat --only chapter6      one study (several names allowed)
run_all.bat --estimate           expected duration of each study on this machine
```

Each study writes `experiments/<study>_metaheuristics_<hash>/`. The name is a hash of the settings
that decide the runs: rerunning the same study resumes from its checkpoints.

Chapters 5 and 6 search on the surrogates deployed in `problems/chapter5/surrogate_models/` and
`problems/chapter6/surrogate_models/`: those of the thesis are shipped there (see the `README.md`
of these folders).

## Configuration

- `comparison_config.py`: the list of the studies and the protocol shared by all of them
  (instances, tuning, evaluation, parallelism, statistics, report, figures, the solvers and their
  grids).
- `problems/problem_<study>.py`: the binding of a study (its instances, its operators, its
  `problem_dict`) and `STUDY_CONFIG`, the settings in which the study departs from the shared
  protocol (population, generations, grids, and the tests of its chapter).
- `problems/<study>/`: the model and its parameters.

Precedence: `CONFIG` of `comparison_config.py`, then `STUDY_CONFIG`, then `RUN["overrides"][study]`.

## Layout

```
run_all.bat                 launcher
comparison_config.py        studies and protocol
appendix_summary.py         Appendices B, C and D: their summary from thesis_results/ or a run
thesis_results/             per-instance results of the thesis, Appendices B, C and D
methods_comparison/
  run_all.py                runs the studies
  core/                     the pipeline of a study (instances, tuning, evaluation, analysis)
  solvers/                  GA, ES, PSO, GWO, CS; NSGA-II, NSGA-III, MOCS, MOPSO, MOGWO
  analysis/                 scores, statistical tests, tables, indicators, appendix summaries
  figures/                  figures
  utils/                    hypervolume, statistics, checkpoints, parallelism, validation
problems/
  problem_<study>.py        the binding of a study
  <study>/                  its model, parameters and data
```
