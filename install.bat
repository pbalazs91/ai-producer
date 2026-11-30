@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  python -m venv .venv
) else (
  py -3.12 -m venv .venv
)
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m compileall -q app.py producer.py tsumugi_guitar.py vocal_synth.py neural_vocal.py
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pytest -q
if errorlevel 1 goto failed
echo Installation and smoke tests completed. Run start.bat.
pause
exit /b 0
:failed
echo Setup failed. See the error above. Python 3.12 is recommended.
pause
exit /b 1
