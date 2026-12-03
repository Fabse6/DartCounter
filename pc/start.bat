@echo off
rem DartCounter starten (Windows). Legt beim ersten Mal die Umgebung .venv an.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
    py -3 -m venv .venv || python -m venv .venv
    .venv\Scripts\pip install -r requirements.txt
)
.venv\Scripts\python app.py %*
