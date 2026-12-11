"""Toy replay of Appendix A, run from AnnexeA: the runs of GH and RR, two per instance, with the
Gurobi references, the tuned parameters and the gaps of the thesis, as

    python experiment.py --exact-from thesis_results/exact.csv --params-from thesis_results/params.json
                         --methods GH RR --thesis-gaps

with 2 runs per instance instead of 100 (set here, at run time). Results in results/toy. Every
peak load and gap of these runs must equal its value in thesis_results/runs.csv.gz bit for bit.

    python ../verification/toy_annexe_a.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")

import experiment as E  # noqa: E402

RUNS = 2
OUT = Path("results") / "toy"


def main() -> None:
    shutil.rmtree(OUT, ignore_errors=True)
    E.N_EXECUTIONS = RUNS
    sys.argv = ["experiment.py", "--exact-from", "thesis_results/exact.csv",
                "--params-from", "thesis_results/params.json", "--methods", "GH", "RR", "--thesis-gaps",
                "--out", str(OUT)]
    E.main()
    new = pd.read_csv(OUT / "runs.csv.gz", float_precision="round_trip")
    old = pd.read_csv("thesis_results/runs.csv.gz", float_precision="round_trip")
    old = old[old.method.isin(["GH", "RR"]) & (old.run < RUNS)]
    both = new.merge(old, on=["method", "instance_id", "run"], suffixes=("", "_thesis"))
    expected = 2 * 40 * RUNS
    assert len(new) == len(old) == len(both) == expected, f"{len(new)} runs, {expected} expected"
    assert np.array_equal(both.peak_load.to_numpy(), both.peak_load_thesis.to_numpy()), \
        "peak loads differ from those of the thesis"
    assert np.array_equal(both.gap.to_numpy(), both.gap_thesis.to_numpy()), "gaps differ from those of the thesis"
    exact = pd.read_csv(OUT / "exact.csv", float_precision="round_trip")
    assert exact.equals(pd.read_csv("thesis_results/exact.csv", float_precision="round_trip")), "exact.csv"
    assert len(pd.read_csv(OUT / "bounds.csv")) == 80, "bounds of GH and RR on the 40 instances"
    print(f"AnnexeA toy replay passed ! ({len(both)} runs of GH and RR, peak loads and gaps equal to the thesis)")


if __name__ == "__main__":
    main()
