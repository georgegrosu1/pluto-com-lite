@echo off
rem Start pluto-com-lite with the project virtual environment.
rem   run.bat          -> auto-connects to the first Pluto found
rem   run.bat --sim    -> simulator (no hardware)
cd /d "%~dp0"
".venv\Scripts\python.exe" run.py %*
