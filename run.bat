@echo off
REM Double-click launcher: runs the pipeline with the project's venv python.
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" run.py %*
echo.
echo ============================================
echo Done. Results are in the "outputs" folder.
echo ============================================
pause
