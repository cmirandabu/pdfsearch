@echo off
title Research Galaxy

:: Check Docker is running
docker info >nul 2>&1
if errorlevel 1 (
    echo Docker Desktop is not running.
    echo Please start Docker Desktop and try again.
    pause
    exit /b 1
)

echo Starting Research Galaxy...
docker-compose up --build -d

echo.
echo Research Galaxy is starting up.
echo This may take a few minutes on first launch.
echo.
echo Opening browser in 15 seconds...
timeout /t 15 /nobreak >nul

start http://localhost:7860/static/galaxy.html

echo.
echo To stop the app, run "Stop Research Galaxy.bat"
pause
