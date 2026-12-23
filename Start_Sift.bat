@echo off
setlocal
cd /d "%~dp0"
title Sift - document workspace
echo Starting Sift. This window runs the local server.
echo Use a short folder path such as D:\Sift if Windows reports long file names.
set "REQ=requirements-ai.txt"
set "STAMP=.venv\sift-ai-v3.ready"
if /I "%~1"=="--lite" (
  set "REQ=requirements.txt"
  set "STAMP=.venv\sift-lite-v3.ready"
)
if exist ".venv\Scripts\python.exe" goto packages
python -c "import sys; assert (3,11) <= sys.version_info[:2] <= (3,13) and sys.maxsize > 2**32" >nul 2>&1
if errorlevel 1 goto trylauncher
python -m venv .venv
if errorlevel 1 goto failed
goto packages
:trylauncher
for %%V in (3.13 3.12 3.11) do (
  py -%%V -c "import sys; assert sys.maxsize > 2**32" >nul 2>&1
  if not errorlevel 1 (
    py -%%V -m venv .venv
    if errorlevel 1 goto failed
    goto packages
  )
)
echo Install 64-bit Python 3.12 or 3.13 from python.org and include Python on PATH.
goto failed
:packages
if exist "%STAMP%" goto startserver
echo Installing dependencies in a private environment. Internet is needed for setup.
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r "%REQ%"
if errorlevel 1 goto failed
echo ready>"%STAMP%"
echo ready>".venv\sift-lite-v3.ready"
:startserver
".venv\Scripts\python.exe" run.py %*
if errorlevel 1 goto failed
exit /b 0
:failed
echo Start failed. Check the message above. Quick_Demo.bat skips the AI downloads.
pause
exit /b 1
