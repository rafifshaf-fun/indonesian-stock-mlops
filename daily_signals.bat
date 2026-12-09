@echo off
rem Today's LQ45 signals: starts Docker if needed, fetches prices, restarts the API, predicts.
rem Arguments pass through, e.g.  daily_signals.bat --skip-ingest   or   daily_signals.bat BBCA TLKM
cd /d "%~dp0"
"venv\Scripts\python.exe" scripts\daily_signals.py %*
set RC=%ERRORLEVEL%
echo.
pause
exit /b %RC%
