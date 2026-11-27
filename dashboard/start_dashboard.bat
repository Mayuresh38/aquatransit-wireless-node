@echo off
title AquaTransit Local Authority Telemetry Command Center
echo ==================================================================
echo >>> STARTING AQUATRANSIT AUTHORITY TELEMETRY SERVER <<<
echo ==================================================================
cd /d "%~dp0\backend"
python server.py
pause
