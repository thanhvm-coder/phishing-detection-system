@echo off
setlocal
chcp 65001 >nul
title Phishing Detection API Server (127.0.0.1:5000)

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [LOI] Khong tim thay moi truong ao ".venv\Scripts\python.exe".
    echo Hay cai dat truoc bang cac lenh sau:
    echo   python -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

if not exist "ml_pipeline\artifacts\xgboost_model.json" (
    echo [CANH BAO] Chua tim thay ml_pipeline\artifacts\xgboost_model.json.
    echo Hay chay huan luyen truoc: .venv\Scripts\python.exe -m ml_pipeline.train_xgboost
    echo.
)

if not exist "ml_pipeline\artifacts\urlnet.onnx" (
    echo [CANH BAO] Chua tim thay ml_pipeline\artifacts\urlnet.onnx.
    echo Hay chay huan luyen truoc: .venv\Scripts\python.exe -m ml_pipeline.train_urlnet
    echo.
)

echo ============================================================================
echo   Phishing Detection System - Flask REST API (Waitress WSGI)
echo   Dia chi   : http://127.0.0.1:5000
echo   Endpoints : GET  /api/health
echo               POST /api/check-url
echo               POST /api/check-urls  (toi da 50 URLs/request)
echo   Nhan Ctrl+C de dung server.
echo ============================================================================
echo.

".venv\Scripts\python.exe" -m backend.app
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo [LOI] Server da dung voi ma loi %EXIT_CODE%.
    echo Kiem tra xem cong 5000 co dang bi chiem boi tien trinh khac hay khong.
)

echo.
pause
exit /b %EXIT_CODE%
