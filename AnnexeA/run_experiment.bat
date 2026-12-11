@echo off
REM ---------------------------------------------------------------------------
REM Appendix A: the full protocol (instances, Gurobi, tuning, 100 runs per method
REM and instance, bounds) -> results\, then its report -> results\report\.
REM
REM   run_experiment.bat
REM       the full protocol: days (Gurobi reaches its 30-minute limit on 22 instances)
REM   run_experiment.bat --exact-from thesis_results\exact.csv --params-from thesis_results\params.json --thesis-gaps
REM       the Gurobi references and the tuned parameters of the thesis: runs and bounds only,
REM       gaps computed as in the thesis (see README.md)
REM   (--methods GH RR ... for a subset of the seven methods)
REM
REM Gurobi with a licence is needed. Times are measured: run nothing else meanwhile.
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"
python experiment.py %*
if errorlevel 1 goto :end
python report.py --results results --out results\report
:end
set CODE=%ERRORLEVEL%
endlocal & exit /b %CODE%
