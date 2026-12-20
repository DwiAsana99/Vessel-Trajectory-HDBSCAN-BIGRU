@echo off
cd /d "%~dp0"
set "ENVDIR=%USERPROFILE%\miniconda3\envs\aisrev"
set "PATH=%ENVDIR%;%ENVDIR%\Library\bin;%ENVDIR%\Scripts;%PATH%"
set PYTHONUNBUFFERED=1
set TF_CPP_MIN_LOG_LEVEL=2
set TF_FORCE_GPU_ALLOW_GROWTH=true
echo [%time%] ULANG 1 target 525119079-1 >> STATUS.txt
"%ENVDIR%\python.exe" run_experiment.py --config config_more2.yaml >> run_log_ulang.txt 2>&1
echo [%time%] ULANG selesai >> STATUS.txt
