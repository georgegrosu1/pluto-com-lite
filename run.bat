@echo off
rem pluto-com-lite - the single entry point.
rem
rem   run.bat                 connect to the first Pluto found; if there is none, simulator mode
rem   run.bat --sim           simulator mode (no hardware)
rem   run.bat --uri ip:192.168.2.1
rem
rem The first run sets up the environment: .venv (Python packages from requirements.txt) and,
rem when conda is available, .libiio (libiio 0.25 from conda-forge, needed for the hardware).
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" goto :libiio

echo [setup] Creating the Python environment in .venv ...
rem The first interpreter that is Python 3.10 or newer.
set "PY="
for %%P in ("py -3.13" "py -3.12" "py -3.11" "py -3.10" "python" "C:\ProgramData\miniconda3\python.exe" "%USERPROFILE%\miniconda3\python.exe") do (
    if not defined PY (
        %%~P -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul && set "PY=%%~P"
    )
)
if not defined PY (
    echo [setup] Python 3.10 or newer was not found. Install it, then run run.bat again.
    pause
    exit /b 1
)
echo [setup] Using %PY%
%PY% -m venv .venv || goto :setup_failed
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :setup_failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :setup_failed

:libiio
if exist ".libiio\Library\bin\libiio.dll" goto :start
if exist ".libiio\nolibiio" goto :start
rem conda.bat needs to be called by its full path (it finds its install through %~dp0).
set "CONDA="
for /f "delims=" %%C in ('where conda.bat 2^>nul') do if not defined CONDA set "CONDA=%%C"
for %%C in ("C:\ProgramData\miniconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "%USERPROFILE%\anaconda3") do (
    if not defined CONDA if exist "%%~C\condabin\conda.bat" set "CONDA=%%~C\condabin\conda.bat"
)
if defined CONDA (
    echo [setup] Installing libiio 0.25 from conda-forge into .libiio ...
    call "%CONDA%" create -y -p .libiio -c conda-forge libiio=0.25 && goto :start
)
echo [setup] libiio was not installed: the app will run in simulator mode only.
echo [setup] For the hardware:  conda create -p .libiio -c conda-forge libiio=0.25
echo [setup] (delete .libiio\nolibiio to retry automatically on the next start)
if not exist ".libiio" mkdir ".libiio"
type nul > ".libiio\nolibiio"

:start
".venv\Scripts\python.exe" -m pluto_com_lite.app %*
exit /b %errorlevel%

:setup_failed
echo [setup] Setup failed. Delete the .venv folder and run run.bat again.
pause
exit /b 1
