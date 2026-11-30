@echo off
REM Double-click to launch the web app in your browser.
cd /d "%~dp0"
"%~dp0.venv\Scripts\streamlit.exe" run app.py
pause
