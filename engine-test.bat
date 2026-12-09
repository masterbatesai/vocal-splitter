@echo off
cd /d "%~dp0"
title Vocal Splitter - engine test
echo Timing each separation engine on a short piece of music.
echo (You can also drop a song on this file to test with it.)
echo.
vocal-splitter-cli.exe --bench %*
echo.
pause
