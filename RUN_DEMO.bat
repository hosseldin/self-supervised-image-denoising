@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "demo=m3\final\C17\m3\demo\index.html"
pushd "%~dp0" || goto unavailable
echo C17 - Saved denoising comparison
echo Checking the offline package before opening the demo...
if not exist "%demo%" goto missing
if not exist "VERIFY_RESULTS.bat" goto missing
call ".\VERIFY_RESULTS.bat" /package-only
if errorlevel 1 goto failed
if /i "%~1"=="/check-only" goto done
start "" "%CD%\%demo%"
if not errorlevel 1 goto done
echo Could not open the demo. Open "%CD%\%demo%" in a browser.
goto failed

:done
popd
exit /b 0

:missing
echo Missing VERIFY_RESULTS.bat or "%demo%".
echo Extract the entire repository before running this demo.
:failed
popd
goto stop
:unavailable
echo Could not access the folder containing RUN_DEMO.bat.
:stop
if /i not "%~1"=="/check-only" pause
exit /b 1
