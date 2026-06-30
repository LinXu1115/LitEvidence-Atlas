@echo off
setlocal
cd /d "%~dp0"

set "PS_EXE="

where powershell.exe >nul 2>nul
if "%ERRORLEVEL%"=="0" (
  set "PS_EXE=powershell.exe"
  goto run_launcher
)

where pwsh.exe >nul 2>nul
if "%ERRORLEVEL%"=="0" (
  set "PS_EXE=pwsh.exe"
  goto run_launcher
)

echo PowerShell was not found on this computer.
echo Trying to install Microsoft PowerShell with winget...

where winget.exe >nul 2>nul
if not "%ERRORLEVEL%"=="0" goto no_winget

winget install --id Microsoft.PowerShell --source winget --accept-source-agreements --accept-package-agreements
if not "%ERRORLEVEL%"=="0" goto install_failed

where pwsh.exe >nul 2>nul
if "%ERRORLEVEL%"=="0" (
  set "PS_EXE=pwsh.exe"
  goto run_launcher
)

where powershell.exe >nul 2>nul
if "%ERRORLEVEL%"=="0" (
  set "PS_EXE=powershell.exe"
  goto run_launcher
)

goto install_failed

:no_winget
echo.
echo winget is not available, so this launcher cannot install PowerShell automatically.
echo Opening the official PowerShell download page...
start "" "https://learn.microsoft.com/powershell/scripting/install/installing-powershell-on-windows"
echo Install PowerShell, then run Start-LitKb-Local.cmd again.
pause
exit /b 1

:install_failed
echo.
echo PowerShell installation did not finish successfully.
echo Opening the official PowerShell download page...
start "" "https://learn.microsoft.com/powershell/scripting/install/installing-powershell-on-windows"
echo Install PowerShell, then run Start-LitKb-Local.cmd again.
pause
exit /b 1

:run_launcher
echo Using %PS_EXE% to start litkb...
"%PS_EXE%" -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-LitKb-Local.ps1"
pause
