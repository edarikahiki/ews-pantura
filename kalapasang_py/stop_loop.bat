@echo off
REM Hentikan loop_forecast.bat. Run yang lagi jalan diselesaikan dulu, abis itu loop berhenti.
cd /d "%~dp0"
if not exist EWS mkdir EWS
type nul > EWS\STOP
echo Loop EWS bakal berhenti setelah run yang lagi jalan selesai.
echo Kalau mau berhenti sekarang juga, tutup jendela "EWS rob loop".
pause
