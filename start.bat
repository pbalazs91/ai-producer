@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

rem Default cache is on the C: user profile; no administrator privileges needed.
set "MUSIC_CACHE_ROOT=%LOCALAPPDATA%\MusicMaker\cache"
set "TEMP=%MUSIC_CACHE_ROOT%\temp"
set "TMP=%TEMP%"
set "HF_HOME=%MUSIC_CACHE_ROOT%\huggingface"
set "TORCH_HOME=%MUSIC_CACHE_ROOT%\torch"
set "PIP_CACHE_DIR=%MUSIC_CACHE_ROOT%\pip"
set "UV_CACHE_DIR=%MUSIC_CACHE_ROOT%\uv"
set "XDG_CACHE_HOME=%MUSIC_CACHE_ROOT%\xdg"
for %%D in ("%TEMP%" "%HF_HOME%" "%TORCH_HOME%" "%PIP_CACHE_DIR%" "%UV_CACHE_DIR%" "%XDG_CACHE_HOME%") do if not exist "%%~D" mkdir "%%~D"
set "OPENBLAS_NUM_THREADS=1"
set "OMP_NUM_THREADS=1"
set "MKL_NUM_THREADS=1"
set "NUMBA_NUM_THREADS=1"
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run install.bat first.
  pause
  exit /b 1
)
echo Cache: %MUSIC_CACHE_ROOT%
echo Starting AI Producer on http://127.0.0.1:7862
".venv\Scripts\python.exe" -c "import ast,pathlib; [ast.parse(pathlib.Path(f).read_text(encoding='utf-8'), filename=f) for f in tuple(p.name for p in pathlib.Path('.').glob('*.py'))]; print('Python syntax OK')"
if errorlevel 1 goto failed
echo Keep this window open, or run stop.bat to stop the server.
".venv\Scripts\python.exe" -m streamlit run "%~dp0app.py" --server.address 127.0.0.1 --server.port 7862 --browser.gatherUsageStats false
if errorlevel 1 goto failed
exit /b 0
:failed
echo AI Producer startup failed. Copy the complete error printed above.
pause
exit /b 1
