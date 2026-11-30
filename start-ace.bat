@echo off
setlocal
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

rem Default cache is on the C: user profile; no administrator privileges needed.
if not defined MUSIC_CACHE_ROOT set "MUSIC_CACHE_ROOT=%LOCALAPPDATA%\MusicMaker\cache"
set "TEMP=%MUSIC_CACHE_ROOT%\acestep-temp"
set "TMP=%TEMP%"
set "ACESTEP_TMPDIR=%TEMP%"
set "HF_HOME=%MUSIC_CACHE_ROOT%\huggingface"
set "TORCH_HOME=%MUSIC_CACHE_ROOT%\torch"
set "PIP_CACHE_DIR=%MUSIC_CACHE_ROOT%\pip"
set "UV_CACHE_DIR=%MUSIC_CACHE_ROOT%\uv"
set "XDG_CACHE_HOME=%MUSIC_CACHE_ROOT%\xdg"
for %%D in ("%TEMP%" "%HF_HOME%" "%TORCH_HOME%" "%PIP_CACHE_DIR%" "%UV_CACHE_DIR%" "%XDG_CACHE_HOME%") do if not exist "%%~D" mkdir "%%~D"
cd /d "D:\music_maker_studio\ACE-Step-1.5"
if not exist "pyproject.toml" (
  echo Run setup-extra-engines.ps1 first.
  pause
  exit /b 1
)
set ACESTEP_API_HOST=127.0.0.1
set ACESTEP_API_PORT=8001
set ACESTEP_DTYPE=float32
set ACESTEP_DEVICE=cpu
set CUDA_VISIBLE_DEVICES=-1
set ACESTEP_OFFLOAD_TO_CPU=false
set ACESTEP_OFFLOAD_DIT_TO_CPU=false
set ACESTEP_USE_FLASH_ATTENTION=false
set ACESTEP_COMPILE_MODEL=false
set ACESTEP_INIT_LLM=false
set ACESTEP_NO_INIT=true
set ACESTEP_LM_BACKEND=pt
set ACESTEP_QUEUE_WORKERS=1
set ACESTEP_GENERATION_TIMEOUT=7200
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
set MKL_NUM_THREADS=1
echo Starting ACE-Step safe default: CPU only, FP32
if not exist ".venv\Scripts\acestep-api.exe" (
  echo ACE-Step environment missing. Run setup-extra-engines.ps1 -SkipPiper once.
  pause
  exit /b 1
)
set "VIRTUAL_ENV=%CD%\.venv"
set "PATH=%VIRTUAL_ENV%\Scripts;%PATH%"
set "PYTHONHOME="
set "PYTHONPATH="
".venv\Scripts\python.exe" "%~dp0ace_compat.py"
if errorlevel 1 pause
