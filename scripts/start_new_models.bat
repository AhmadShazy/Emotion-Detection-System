@echo off
setlocal
rem ==================================================================
rem  EXPERIMENTAL: starts this copy of the app with the bake-off models
rem  (docs/MODEL_BAKEOFF.md) on port 8001, so it can run next to the
rem  normal app on port 8000. Close this window to stop it.
rem ==================================================================
cd /d "%~dp0.."
if "%EDS_NEW_PORT%"=="" set "EDS_NEW_PORT=8001"

set "FACE_MODEL=emotieff"
set "VOICE_MODEL=sb_e2v"
set "LIVE_ASR_ENGINE=sensevoice"

rem Trial results must not reach the LLM module. The single space matters: an
rem empty value would delete the variable and the address in .env would be used.
set "LLM_ENDPOINT_URL= "

set "PATH=C:\ffmpeg\ffmpeg-master-latest-win64-gpl\bin;%PATH%"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "HF_HUB_DISABLE_TELEMETRY=1"
chcp 65001 >nul
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
title NEW MODELS - port %EDS_NEW_PORT% - close this window to stop

if not exist ".venv\Scripts\python.exe" (
    echo  ERROR: .venv was not found in %CD%.
    pause
    exit /b 1
)
echo  Starting the NEW-MODELS copy. Wait for "API ready", then open:
echo      http://localhost:%EDS_NEW_PORT%
".venv\Scripts\python.exe" -m uvicorn api:app --host 127.0.0.1 --port %EDS_NEW_PORT%
pause
