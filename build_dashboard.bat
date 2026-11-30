@echo off
REM Double-click launcher: builds the SQL-backed dashboard.
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" build_dashboard.py
echo.
echo ============================================
echo Open "outputs\dashboard.html" in your browser.
echo ============================================
pause
