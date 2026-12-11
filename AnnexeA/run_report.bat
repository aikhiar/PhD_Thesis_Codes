@echo off
REM ---------------------------------------------------------------------------
REM Appendix A: the figures, tables and quoted values of the section "Summary
REM of Computational Results", from the run of the thesis (thesis_results\).
REM
REM   run_report.bat   -> report\  (a few seconds; no solver needed)
REM ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"
python report.py %*
set CODE=%ERRORLEVEL%
endlocal & exit /b %CODE%
