@echo off
REM Loop EWS rob: semua lokasi tiap siklus STOFS baru (tiap 6 jam), terus sampai dihentikan.
REM Berhenti: dobel klik stop_loop.bat (run yang lagi jalan diselesaikan dulu), atau tutup jendela ini.
REM Sehari sekali:  .\loop_forecast.bat --every-hours 24
REM Log: EWS\loop_log.txt, ringkasan run: EWS\<lokasi>\runs.csv

REM cari conda: isi CONDA_ROOT manual kalau gak ketemu otomatis
set "CONDA_ROOT="
for %%D in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\miniforge3" "%USERPROFILE%\anaconda3" "C:\ProgramData\miniconda3" "C:\ProgramData\miniforge3" "C:\ProgramData\anaconda3" "E:\miniconda3" "E:\miniforge3" "E:\anaconda3" "D:\miniconda3" "D:\miniforge3" "D:\anaconda3") do (
  if not defined CONDA_ROOT if exist "%%~D\Scripts\activate.bat" set "CONDA_ROOT=%%~D"
)
if not defined CONDA_ROOT (
  echo Conda gak ketemu. Isi CONDA_ROOT di loop_forecast.bat ^(hasil "where conda" tanpa \Scripts\conda.exe^).
  exit /b 1
)
call "%CONDA_ROOT%\Scripts\activate.bat" kalapasang
set HDF5_USE_FILE_LOCKING=FALSE
cd /d "%~dp0"
title EWS rob loop - tutup jendela ini atau dobel klik stop_loop.bat buat berhenti
python loop_forecast.py %*
pause
