@echo off
REM ---------------------------------------------------------------------------
REM Appendix D: the exact residue-graph algorithm of the energy-overshoot
REM subproblem (Problem PD) against Gurobi, on 1200 synthetic instances
REM (four classes of 300 by number of power levels).
REM
REM   run.bat     -> results\dp_gurobi_per_instance.csv, results\dp_gurobi_table.csv
REM   (the table of the thesis run: python dp_vs_gurobi.py --table-from
REM    thesis_results\dp_gurobi_per_instance.csv)
REM
REM A few minutes. Do not run anything else on the machine: times are measured.
REM The metaheuristic comparison of Appendix D is run by methods_comparison:
REM   Frameworks\methods_comparison\run_all.bat --only appendix_d
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"
python dp_vs_gurobi.py
set CODE=%ERRORLEVEL%
endlocal & exit /b %CODE%
