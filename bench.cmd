@echo off
rem bench.py launcher - always uses the Python 3.12 that has opencv / openpyxl
rem usage: bench quick video.mov    (or: bench pick video.mov --save cfg.json)
setlocal
set PY=%LOCALAPPDATA%\Programs\Python\Python312\python.exe
if not exist "%PY%" (
  for /f "delims=" %%P in ('where python 2^>nul') do set PY=%%P
)
if not exist "%PY%" (
  echo [ERROR] Python 3.12 not found, please install it or put python on PATH.
  exit /b 1
)
"%PY%" "%~dp0bench.py" %*
