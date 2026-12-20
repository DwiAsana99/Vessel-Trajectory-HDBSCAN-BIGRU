@echo off
cd /d "%~dp0"
set "ENVDIR=%USERPROFILE%\miniconda3\envs\aisrev"
set "PATH=%ENVDIR%;%ENVDIR%\Library\bin;%ENVDIR%\Scripts;%PATH%"
set PYTHONUNBUFFERED=1
set TF_CPP_MIN_LOG_LEVEL=2
set TF_FORCE_GPU_ALLOW_GROWTH=true
echo [%time%] HELDOUT2 mulai >> STATUS.txt
if not exist hasil_ho\t00\DONE.txt (
  "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_00.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t00\DONE.txt
  if not exist hasil_ho\t00\DONE.txt "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_00.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t00\DONE.txt
  echo [%time%] target 1/12 selesai >> STATUS.txt
)
if not exist hasil_ho\t01\DONE.txt (
  "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_01.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t01\DONE.txt
  if not exist hasil_ho\t01\DONE.txt "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_01.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t01\DONE.txt
  echo [%time%] target 2/12 selesai >> STATUS.txt
)
if not exist hasil_ho\t02\DONE.txt (
  "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_02.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t02\DONE.txt
  if not exist hasil_ho\t02\DONE.txt "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_02.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t02\DONE.txt
  echo [%time%] target 3/12 selesai >> STATUS.txt
)
if not exist hasil_ho\t03\DONE.txt (
  "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_03.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t03\DONE.txt
  if not exist hasil_ho\t03\DONE.txt "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_03.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t03\DONE.txt
  echo [%time%] target 4/12 selesai >> STATUS.txt
)
if not exist hasil_ho\t04\DONE.txt (
  "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_04.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t04\DONE.txt
  if not exist hasil_ho\t04\DONE.txt "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_04.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t04\DONE.txt
  echo [%time%] target 5/12 selesai >> STATUS.txt
)
if not exist hasil_ho\t05\DONE.txt (
  "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_05.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t05\DONE.txt
  if not exist hasil_ho\t05\DONE.txt "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_05.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t05\DONE.txt
  echo [%time%] target 6/12 selesai >> STATUS.txt
)
if not exist hasil_ho\t06\DONE.txt (
  "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_06.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t06\DONE.txt
  if not exist hasil_ho\t06\DONE.txt "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_06.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t06\DONE.txt
  echo [%time%] target 7/12 selesai >> STATUS.txt
)
if not exist hasil_ho\t07\DONE.txt (
  "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_07.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t07\DONE.txt
  if not exist hasil_ho\t07\DONE.txt "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_07.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t07\DONE.txt
  echo [%time%] target 8/12 selesai >> STATUS.txt
)
if not exist hasil_ho\t08\DONE.txt (
  "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_08.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t08\DONE.txt
  if not exist hasil_ho\t08\DONE.txt "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_08.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t08\DONE.txt
  echo [%time%] target 9/12 selesai >> STATUS.txt
)
if not exist hasil_ho\t09\DONE.txt (
  "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_09.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t09\DONE.txt
  if not exist hasil_ho\t09\DONE.txt "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_09.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t09\DONE.txt
  echo [%time%] target 10/12 selesai >> STATUS.txt
)
if not exist hasil_ho\t10\DONE.txt (
  "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_10.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t10\DONE.txt
  if not exist hasil_ho\t10\DONE.txt "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_10.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t10\DONE.txt
  echo [%time%] target 11/12 selesai >> STATUS.txt
)
if not exist hasil_ho\t11\DONE.txt (
  "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_11.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t11\DONE.txt
  if not exist hasil_ho\t11\DONE.txt "%ENVDIR%\python.exe" run_experiment_heldout.py --config config_ho_11.yaml >> run_log_ho.txt 2>&1 && echo done > hasil_ho\t11\DONE.txt
  echo [%time%] target 12/12 selesai >> STATUS.txt
)
echo [%time%] HELDOUT2 selesai >> STATUS.txt
