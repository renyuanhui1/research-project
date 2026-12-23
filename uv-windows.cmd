@echo off
setlocal
set "UV_PROJECT_ENVIRONMENT=%LOCALAPPDATA%\research-project\venv"
uv.exe --directory "%~dp0." %*
exit /b %errorlevel%
