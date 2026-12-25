@echo off
rem Voice-command measurement launcher: video -> manual ROI pick -> mark key pages
rem -> console result. One test per video, no Excel output.
rem Drop a video file onto this .cmd, or double-click and paste the path.
rem All Chinese prompts live in bench.py / bench_menu.py to avoid codepage issues.
setlocal
set PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe
if not exist "%PY%" (
  for /f "delims=" %%P in ('where python 2^>nul') do set PY=%%P
)
if not exist "%~dp0bench.py" (
  echo [ERROR] bench.py not found next to this file.
  pause
  exit /b 1
)
if "%~1"=="" (
  "%PY%" "%~dp0bench.py" pagesquick --mode voice
) else (
  "%PY%" "%~dp0bench.py" pagesquick --mode voice "%~1"
)
echo.
pause
