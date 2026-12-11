"""
appendix_summary.py  --  the figure, tables and values of the "Summary of
Computational Results" of Appendices B, C and D.

From the per-instance results of the thesis, shipped in thesis_results/:

    python appendix_summary.py appendix_b
    python appendix_summary.py appendix_c
    python appendix_summary.py appendix_d

writes, in appendix_summary/<study>/:
    appB_objective.pdf | appC_hv.pdf | appD_hv.pdf   the figure of the appendix
    table_summary.csv     mean objective or hypervolume, Friedman average rank,
                          mean time (Appendix B: and average rank on the time),
                          Friedman test(s)
    table_pairwise.csv    Cliff's delta and Wilcoxon p-value of every pair, and
                          significance at the Bonferroni threshold
    numbers.txt           the other values quoted in the text of the appendix

From a new run of the study (run_all.bat --only appendix_c), whose runner writes
the same outputs in Results Analysis/Appendix Summary, or again with:

    python appendix_summary.py appendix_c --data "experiments/runs/appendix_c_<hash>/Results Analysis"

thesis_results/<study>/ holds, per instance and method, the mean and standard
deviation over the 30 runs of the thesis of the objective (Appendix B) or the
hypervolume (Appendices C and D) and of the execution time, and the IGD+,
epsilon and spacing indicators (Appendices C and D): the files that the
framework writes in the Data folders of Results Analysis.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from methods_comparison.analysis.appendix import SPECS, write_appendix  # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("study", choices=sorted(SPECS))
    ap.add_argument("--data", default=None,
                    help="Results Analysis folder of a run (default: thesis_results/<study>)")
    ap.add_argument("--out", default=None, help="output folder (default: appendix_summary/<study>)")
    a = ap.parse_args(argv)
    data = a.data or os.path.join(HERE, "thesis_results", a.study)
    out = a.out or os.path.join(HERE, "appendix_summary", a.study)
    write_appendix(data, a.study, out)
    print(f"\noutputs in {out}")


if __name__ == "__main__":
    main()
