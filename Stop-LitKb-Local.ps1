# ============================================================
#  litkb - Local stopper (Windows / PowerShell)
#  Stops uvicorn processes started from this package and anything
#  currently listening on 127.0.0.1:8000.
# ============================================================
$ErrorActionPreference = "Continue"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$App = Join-Path $Root "LibKb-main"
$Port = 8000
$HashText = [System.Text.Encoding]::UTF8.GetBytes((Resolve-Path -LiteralPath $App).Path.ToLowerInvariant())
$Hash = [System.BitConverter]::ToString([System.Security.Cryptography.SHA1]::Create().ComputeHash($HashText)).Replace("-", "").Substring(0, 10).ToLowerInvariant()
$Venv = Join-Path (Join-Path $Env:LOCALAPPDATA "litkb-local") ("venv-" + $Hash)

Write-Host "Stopping litkb local server..." -ForegroundColor Cyan

$targets = New-Object System.Collections.Generic.HashSet[int]

# 1) Stop the process that owns the web port.
try {
  $listeners = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
  foreach ($conn in $listeners) {
    if ($conn.OwningProcess -gt 0) { [void]$targets.Add([int]$conn.OwningProcess) }
  }
} catch {}

# 2) Also catch uvicorn launched from this folder, even if it failed to bind.
try {
  $escapedApp = [regex]::Escape($App)
  $escapedVenv = [regex]::Escape($Venv)
  $procs = Get-CimInstance Win32_Process | Where-Object {
    ($_.CommandLine -match "uvicorn") -and
    ($_.CommandLine -match "server:app") -and
    (($_.CommandLine -match $escapedApp) -or ($_.CommandLine -match $escapedVenv) -or ($_.CommandLine -match "--port\s+$Port"))
  }
  foreach ($proc in $procs) {
    if ($proc.ProcessId -gt 0) { [void]$targets.Add([int]$proc.ProcessId) }
  }
} catch {}

if ($targets.Count -eq 0) {
  Write-Host "No litkb server is listening on port $Port." -ForegroundColor Yellow
  Write-Host "Your data stays in LibKb-main\data\litkb.db." -ForegroundColor DarkGray
  exit 0
}

foreach ($targetPid in $targets) {
  try {
    $p = Get-Process -Id $targetPid -ErrorAction SilentlyContinue
    if ($p) {
      Write-Host ("Stopping PID {0} ({1})" -f $targetPid, $p.ProcessName) -ForegroundColor DarkGray
      Stop-Process -Id $targetPid -Force -ErrorAction SilentlyContinue
    }
  } catch {}
}

Start-Sleep -Seconds 1
$stillListening = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($stillListening) {
  Write-Host "Port $Port is still in use. You may need to close the remaining server window manually." -ForegroundColor Red
  exit 1
}

Write-Host "litkb local server stopped. Your data stays in LibKb-main\data\litkb.db." -ForegroundColor Green
