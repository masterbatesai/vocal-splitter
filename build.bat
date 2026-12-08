@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Vocal Splitter - build
echo.
echo  ===  Building Vocal Splitter (Rust)  ===
echo.

where cargo >nul 2>&1
if errorlevel 1 goto :norust

rem The default build runs on any 64-bit Windows 10/11 PC, so it can be shared.
rem "build.bat fast" optimises for THIS PC's processor (a bit faster, but the
rem .exe may not start on other PCs - don't share that one).
rem +crt-static puts the Visual C++ runtime inside the .exe (no VCRUNTIME140.dll needed).
set "RUSTFLAGS=-C target-feature=+crt-static"
if /i "%~1"=="fast" (
  set "RUSTFLAGS=-C target-feature=+crt-static -C target-cpu=native"
  echo Building for THIS PC only - do not share this .exe.
) else (
  echo Building a shareable .exe - runs on any 64-bit Windows 10/11 PC.
)
echo The first build downloads and compiles the libraries, about 5-10 minutes.
echo.

cargo build --release --bins
if errorlevel 1 goto :fail

if not exist dist mkdir dist
copy /y "target\release\VocalSplitter.exe" dist\ >nul || goto :fail
copy /y "target\release\vocal-splitter-cli.exe" dist\ >nul || goto :fail
echo.
echo  Done. The app is dist\VocalSplitter.exe - one file, you can move it anywhere or share it.
echo  (dist\vocal-splitter-cli.exe is the command-line version.)
echo.
pause
exit /b 0

:norust
echo Rust is not installed.
echo  1. Download rustup-init.exe from https://rustup.rs and run it.
echo  2. If it offers to install the Visual Studio C++ build tools, accept.
echo  3. Open a NEW terminal / double-click build.bat again.
echo.
pause
exit /b 1

:fail
echo.
echo Build failed - see the messages above.
pause
exit /b 1
