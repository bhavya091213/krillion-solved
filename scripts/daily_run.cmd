@echo off
rem For a Windows scheduled task: play today's game signed out, then the popularity replay.
cd /d "%~dp0.."
if not exist data\live mkdir data\live
".venv\Scripts\python.exe" -X utf8 scripts\daily_run.py today --pop-replay >> data\live\daily_run.out.log 2>&1
exit /b %ERRORLEVEL%
