@echo off
REM Jalankan EWS rob sekali. Contoh (dari PowerShell, di folder ini):
REM   .\runmodel.bat --region examples\jakarta_utara.geojson --start "2026-12-17 00:00" --duration 72
REM   .\runmodel.bat --region semarang --delete-old
REM Dobel klik = semua lokasi (jakarta, semarang), jam = siklus STOFS terakhir, 72 jam.
REM Folder kalapasang_py boleh di drive mana aja (C:, D:, E:), semua path relatif.

REM cari conda: isi CONDA_ROOT manual kalau gak ketemu otomatis
set "CONDA_ROOT="
for %%D in ("%USERPROFILE%\miniconda3" "%USERPROFILE%\miniforge3" "%USERPROFILE%\anaconda3" "C:\ProgramData\miniconda3" "C:\ProgramData\miniforge3" "C:\ProgramData\anaconda3" "E:\miniconda3" "E:\miniforge3" "E:\anaconda3" "D:\miniconda3" "D:\miniforge3" "D:\anaconda3") do (
  if not defined CONDA_ROOT if exist "%%~D\Scripts\activate.bat" set "CONDA_ROOT=%%~D"
)
if not defined CONDA_ROOT (
  echo Conda gak ketemu. Isi CONDA_ROOT di runmodel.bat ^(hasil "where conda" tanpa \Scripts\conda.exe^).
  exit /b 1
)
call "%CONDA_ROOT%\Scripts\activate.bat" kalapasang
set HDF5_USE_FILE_LOCKING=FALSE
cd /d "%~dp0"
python runmodel.py %*
REM dobel klik (tanpa argumen): jendela ditahan biar hasilnya kebaca
if "%~1"=="" pause
