@echo off
rem pluto-com-lite - the single entry point.
rem
rem   run.bat                 connect to the first Pluto found; if there is none, simulator mode
rem   run.bat --sim           simulator mode (no hardware)
rem   run.bat --uri ip:192.168.2.1
rem
rem The first run sets up the environment:
rem   * uv (https://docs.astral.sh/uv/) installs Python and the packages pinned in uv.lock
rem     into .venv (it is installed first if it is missing);
rem   * when conda is available, .libiio gets libiio 0.25 from conda-forge (needed for the
rem     hardware; without it the app runs in simulator mode only).
setlocal
set "VIRTUAL_ENV="
cd /d "%~dp0"

rem ------------------------------------------------------------------ uv
where uv >nul 2>nul && goto :uv_ok
if exist "%USERPROFILE%\.local\bin\uv.exe" goto :uv_path
echo [setup] uv was not found. Installing it with the official installer
echo [setup] (https://docs.astral.sh/uv/getting-started/installation/) ...
powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
if not exist "%USERPROFILE%\.local\bin\uv.exe" goto :uv_failed
:uv_path
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
:uv_ok

if exist ".venv\Scripts\python.exe" goto :libiio
echo [setup] Creating the Python environment in .venv with uv ...
uv sync || goto :setup_failed

rem -------------------------------------------------------------- libiio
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

rem --------------------------------------------------------------- start
:start
rem `uv run` first brings .venv in line with uv.lock (a no-op when nothing changed).
uv run pluto-com-lite %*
exit /b %errorlevel%

:uv_failed
echo [setup] uv could not be installed. Install it by hand (see the link above), then
echo [setup] run run.bat again.
pause
exit /b 1

:setup_failed
echo [setup] Setup failed. Delete the .venv folder and run run.bat again.
pause
exit /b 1
