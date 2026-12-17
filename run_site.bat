@echo off
setlocal
cd /d "%~dp0"
echo Checking ReefSound model dependencies...
py -3.11 -c "import flask, numpy, pandas, scipy, sklearn, joblib, soundfile, maad"
if errorlevel 1 (
  echo Required packages are not available to Python 3.11.
  echo Install them with: py -3.11 -m pip install -r requirements.txt
  pause
  exit /b 1
)
echo Starting the local model server at http://127.0.0.1:8000
start "" powershell -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 3; Start-Process 'http://127.0.0.1:8000/'"
py -3.11 -u api_server.py
if errorlevel 1 echo The server stopped. Read the error above.
pause

