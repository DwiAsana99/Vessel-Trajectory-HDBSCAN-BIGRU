@echo off
cd /d "%~dp0"
set "ENVDIR=%USERPROFILE%\miniconda3\envs\aisrev"
set "PATH=%ENVDIR%;%ENVDIR%\Library\bin;%ENVDIR%\Scripts;%PATH%"
set PYTHONUNBUFFERED=1
set TF_CPP_MIN_LOG_LEVEL=2
set TF_FORCE_GPU_ALLOW_GROWTH=true
echo [%time%] HELDOUT mulai >> STATUS.txt
"%ENVDIR%\python.exe" run_experiment_heldout.py --config config_heldout.yaml >> run_log_heldout.txt 2>&1
echo [%time%] HELDOUT selesai >> STATUS.txt
