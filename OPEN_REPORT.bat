@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "report=%~dp0m3\final\C17\m3\report\report.pdf"
if not exist "%report%" goto missing
if /i "%~1"=="/check-only" (
    echo Found final report: "%report%"
    exit /b 0
)
start "" "%report%"
if not errorlevel 1 exit /b 0
echo Could not open the report. Choose a default PDF reader in Windows.
echo "%report%"
goto failed

:missing
echo Missing final report: "%report%"
echo Extract the entire repository before opening the report.
:failed
if /i not "%~1"=="/check-only" pause
exit /b 1
