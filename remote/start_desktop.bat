@echo off
rem Lets the laptop's lichess-bot use this computer for Ruby's thinking. Close this window to stop.
cd /d "%~dp0"
title Ruby desktop listener
:run
python desktop_listener.py
echo The listener stopped. Starting it again in 10 seconds; close this window to stop it.
timeout /t 10 /nobreak >nul
goto run
