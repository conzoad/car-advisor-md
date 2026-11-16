@echo off
rem Car Advisor MD: local LLM (llama.cpp + Qwen3.6-35B-A3B). Arguments are passed to the PowerShell script.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start-llama-server.ps1" %*
pause
