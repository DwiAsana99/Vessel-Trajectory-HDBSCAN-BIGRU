@echo off
setlocal EnableExtensions
cd /d "%~dp0"
rem Pemakaian: JALANKAN.bat          = paket CEPAT (seed 3, horizon 1/5/10, bigru+lstm)
rem            JALANKAN.bat penuh    = paket PENUH (config.yaml, bisa berjam-jam sampai berhari-hari)
set MODE=%1
if "%MODE%"=="" set MODE=cepat
if /i "%MODE%"=="penuh" (set CFG=config.yaml) else (set CFG=config_cepat.yaml)
rem Hentikan run lama (hanya python milik aisrev) agar tidak bentrok
powershell -NoProfile -Command "Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.Path -like '*envs\aisrev*' } | Stop-Process -Force"
timeout /t 4 /nobreak >nul
if exist hasil_cepat if not exist hasil_cepat_run2_bocor ren hasil_cepat hasil_cepat_run2_bocor
if exist run_log.txt move /Y run_log.txt run_log_run2_bocor.txt >nul
set LOG=%~dp0run_log.txt
set ST=%~dp0STATUS.txt
echo [%date% %time%] MULAI mode=%MODE% config=%CFG% > "%ST%"
echo ===== MULAI %date% %time% ===== >> "%LOG%"

rem ---------- 1. Conda ----------
set "CONDA="
for %%P in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%LOCALAPPDATA%\miniconda3" "C:\ProgramData\miniconda3" "C:\ProgramData\anaconda3") do if exist "%%~P\Scripts\conda.exe" if not defined CONDA set "CONDA=%%~P"
if not defined CONDA call :install_conda
if not exist "%CONDA%\Scripts\conda.exe" goto :gagal_conda
set "ENVDIR=%CONDA%\envs\aisrev"

rem ---------- 2. Environment ----------
if not exist "%ENVDIR%\python.exe" (
  echo [%time%] Membuat environment conda aisrev - mohon tunggu 10-20 menit >> "%ST%"
  "%CONDA%\Scripts\conda.exe" create -y -n aisrev --override-channels -c conda-forge python=3.10 numpy=1.23.5 "pandas<2.1" scipy scikit-learn hdbscan pyyaml openpyxl pyarrow cudatoolkit=11.2 cudnn=8.1.0 >> "%LOG%" 2>&1
  if errorlevel 1 goto :gagal
)
"%ENVDIR%\python.exe" -c "import tensorflow" >nul 2>&1
if errorlevel 1 (
  echo [%time%] Memasang TensorFlow 2.10.1 >> "%ST%"
  "%ENVDIR%\python.exe" -m pip install tensorflow==2.10.1 >> "%LOG%" 2>&1
  if errorlevel 1 goto :gagal
)
set "PATH=%ENVDIR%;%ENVDIR%\Library\bin;%ENVDIR%\Scripts;%PATH%"
set PYTHONUNBUFFERED=1
set TF_CPP_MIN_LOG_LEVEL=2

rem ---------- 3. GPU ----------
"%ENVDIR%\python.exe" -c "import tensorflow as tf;print('GPU:',tf.config.list_physical_devices('GPU'))" 2>&1 | findstr /C:"GPU:" >> "%ST%"

rem ---------- 4. Data ----------
set DATA=data_predict_full_interpolated_AIS_A_v2.xlsx
if not exist "%DATA%" copy "..\model_skripsi\model_skripsi\%DATA%" "%DATA%" >> "%LOG%" 2>&1
if not exist "%DATA%" goto :gagal_data

rem ---------- 5. Jalankan ----------
echo [%time%] Tahap 1: clustering >> "%ST%"
"%ENVDIR%\python.exe" run_clustering.py --config %CFG% >> "%LOG%" 2>&1
if errorlevel 1 goto :gagal

echo [%time%] Tahap 2: smoke test (3 epoch) >> "%ST%"
"%ENVDIR%\python.exe" run_experiment.py --smoke --config %CFG% >> "%LOG%" 2>&1
if errorlevel 1 goto :gagal

set TF_FORCE_GPU_ALLOW_GROWTH=true
if /i "%MODE%"=="cepat" start "jalur-B" /min cmd /c jalan_b.bat
echo [%time%] Tahap 3: eksperimen %MODE% - lihat run_log.txt untuk progres >> "%ST%"
"%ENVDIR%\python.exe" run_experiment.py --config %CFG% >> "%LOG%" 2>&1
if errorlevel 1 goto :gagal

if /i "%MODE%"=="cepat" (
  echo [%time%] Menunggu jalur B selesai >> "%ST%"
  call :tunggu_b
)
echo [%time%] Tahap 4: ringkasan >> "%ST%"
if /i "%MODE%"=="penuh" (set RES=hasil\results.csv) else (set RES=hasil_cepat\results.csv)
"%ENVDIR%\python.exe" -m aisrev.summarize %RES% >> "%LOG%" 2>&1
if exist hasil_extra\results.csv "%ENVDIR%\python.exe" -m aisrev.summarize hasil_extra\results.csv >> "%LOG%" 2>&1
if exist hasil_more\results.csv "%ENVDIR%\python.exe" -m aisrev.summarize hasil_more\results.csv >> "%LOG%" 2>&1
echo [%date% %time%] SELESAI. Hasil di folder hasil atau hasil_cepat >> "%ST%"
exit /b 0

:tunggu_b
if exist B_SELESAI.txt exit /b 0
timeout /t 60 /nobreak >nul
goto :tunggu_b

:install_conda
echo [%time%] Mengunduh dan memasang Miniconda >> "%ST%"
curl -L -o "%TEMP%\miniconda_setup.exe" https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe >> "%LOG%" 2>&1
start /wait "" "%TEMP%\miniconda_setup.exe" /InstallationType=JustMe /RegisterPython=0 /S /D=%USERPROFILE%\miniconda3
set "CONDA=%USERPROFILE%\miniconda3"
exit /b 0

:gagal_conda
echo [%date% %time%] GAGAL: conda tidak terpasang. Lihat run_log.txt >> "%ST%"
exit /b 1

:gagal_data
echo [%date% %time%] GAGAL: file data xlsx tidak ditemukan >> "%ST%"
exit /b 1

:gagal
echo [%date% %time%] GAGAL. Lihat 40 baris terakhir run_log.txt >> "%ST%"
exit /b 1
