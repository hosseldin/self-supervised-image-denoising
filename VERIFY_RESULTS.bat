@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "wait=yes"
if /i "%~1"=="/no-pause" set "wait="
if /i "%~1"=="/package-only" set "wait="
set "rc=1"
pushd "%~dp0" || goto unavailable
set "runner=m3\final\C17\RUN_C17.py"
if not exist "%runner%" goto missing
set "PYTHONUTF8=1"
set "PYTHONOPTIMIZE=0"
set "probe=import sys; sys.exit(sys.version_info[:2] not in [(3,12),(3,13)])"
set "pycmd=python"
python -I -B -c "%probe%" >nul 2>&1
if not errorlevel 1 goto ready
set "pycmd=py -3.12"
py -3.12 -I -B -c "%probe%" >nul 2>&1
if not errorlevel 1 goto ready
set "pycmd=py -3.13"
py -3.13 -I -B -c "%probe%" >nul 2>&1
if not errorlevel 1 goto ready
echo Python 3.12 or 3.13 is required. Install Python with the Windows launcher
echo or add it to PATH, then try again. These checks need no extra packages.
goto finish

:ready
%pycmd% -I -B --version
if /i "%~1"=="/package-only" goto package
if not exist "RUN_C17.py" goto missing
echo.
echo [1/2] Checking the original classical results...
%pycmd% -I -B -X utf8 "RUN_C17.py"
if errorlevel 1 goto failed
echo.
echo [2/2] Checking the final submission...
:package
%pycmd% -I -B -X utf8 "%runner%" check
if errorlevel 1 goto failed
set "rc=0"
if /i not "%~1"=="/package-only" echo PASS - Both offline checks completed.
goto finish

:missing
echo Missing verification script. Extract the entire repository and try again.
goto finish
:failed
echo Verification failed. Review the first error above for the affected file.
:finish
popd
goto done
:unavailable
echo Could not access the folder containing VERIFY_RESULTS.bat.
:done
if defined wait pause
exit /b %rc%
