# ============================================================
#  litkb - Local launcher (Windows / PowerShell)
#  No Docker / No Postgres / No GROBID. Defaults to SQLite.
#  Auto-detects the newest installed Python 3.11+ to build the venv,
#  and auto-recreates the venv if an older one is found.
#  ASCII-only on purpose so it parses on any Windows code page.
#  (Chinese docs live in README-LOCAL.md.)
# ============================================================
$ErrorActionPreference = "Stop"

$Root   = Split-Path -Parent $MyInvocation.MyCommand.Path
$App    = Join-Path $Root "LibKb-main"

if ($Root.Length -gt 120) {
  Write-Host ""
  Write-Host "Warning: this package is running from a long folder path." -ForegroundColor Yellow
  Write-Host ("Current path length: {0}" -f $Root.Length) -ForegroundColor Yellow
  Write-Host "For best Windows compatibility, unzip it to a short path such as C:\LibKb-853 or D:\LibKb-853." -ForegroundColor Yellow
  Write-Host ""
}

$HashText = [System.Text.Encoding]::UTF8.GetBytes((Resolve-Path -LiteralPath $App).Path.ToLowerInvariant())
$Hash = [System.BitConverter]::ToString([System.Security.Cryptography.SHA1]::Create().ComputeHash($HashText)).Replace("-", "").Substring(0, 10).ToLowerInvariant()
$VenvRoot = Join-Path $Env:LOCALAPPDATA "litkb-local"
$Venv   = Join-Path $VenvRoot ("venv-" + $Hash)
$Python = Join-Path $Venv "Scripts\python.exe"

Set-Location $App
$env:PYTHONUTF8 = "1"
$env:LITKB_DB_URL = "sqlite:///data/litkb.db"
$env:LITKB_853_PYTHON = $Python

function Stop-OldServerOnPort {
  $targets = New-Object System.Collections.Generic.HashSet[int]
  try {
    $listeners = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
    foreach ($conn in $listeners) {
      if ($conn.OwningProcess -gt 0) { [void]$targets.Add([int]$conn.OwningProcess) }
    }
  } catch {}

  try {
    $procs = Get-CimInstance Win32_Process | Where-Object {
      ($_.CommandLine -match "uvicorn") -and
      ($_.CommandLine -match "server:app") -and
      ($_.CommandLine -match "--port\s+8000")
    }
    foreach ($proc in $procs) {
      if ($proc.ProcessId -gt 0) { [void]$targets.Add([int]$proc.ProcessId) }
    }
  } catch {}

  foreach ($targetPid in $targets) {
    try {
      $p = Get-Process -Id $targetPid -ErrorAction SilentlyContinue
      if ($p) {
        Write-Host ("Stopping old server PID {0} ({1})" -f $targetPid, $p.ProcessName) -ForegroundColor DarkGray
        Stop-Process -Id $targetPid -Force -ErrorAction SilentlyContinue
      }
    } catch {}
  }
  if ($targets.Count -gt 0) { Start-Sleep -Seconds 1 }
}

Stop-OldServerOnPort

# Return the version code (major*100+minor) for an interpreter, or 0 if it fails.
function Get-PyVer([string]$exe, [string[]]$pre) {
  try {
    $a = @($pre) + @("-c", "import sys;print(sys.version_info[0]*100+sys.version_info[1])")
    $o = & $exe @a 2>$null
    if ($LASTEXITCODE -eq 0 -and $o) {
      $n = 0
      if ([int]::TryParse((($o | Select-Object -First 1).ToString().Trim()), [ref]$n)) { return $n }
    }
  } catch {}
  return 0
}

# Find the newest installed Python 3.11+. Returns @{Exe;Pre;Ver} or $null.
function Find-BasePython {
  $cands = New-Object System.Collections.ArrayList

  # 1) The 'py' launcher, asking for specific versions (and the default 3.x).
  if (Get-Command py -ErrorAction SilentlyContinue) {
    foreach ($v in @("-3.13", "-3.12", "-3.11", "-3")) {
      [void]$cands.Add(@{ Exe = "py"; Pre = @($v) })
    }
  }

  # 2) Whatever 'python' / 'python3' is on PATH.
  foreach ($n in @("python", "python3")) {
    $cmd = Get-Command $n -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source) { [void]$cands.Add(@{ Exe = $cmd.Source; Pre = @() }) }
  }

  # 3) Common install locations (per-user and system-wide).
  $roots = @("$Env:LOCALAPPDATA\Programs\Python", $Env:ProgramFiles, ${Env:ProgramFiles(x86)}, "C:\")
  foreach ($ver in @("313", "312", "311")) {
    foreach ($r in $roots) {
      if (-not $r) { continue }
      $p = Join-Path $r "Python$ver\python.exe"
      if (Test-Path $p) { [void]$cands.Add(@{ Exe = $p; Pre = @() }) }
    }
  }

  $best = $null; $bestVer = 0
  foreach ($c in $cands) {
    $v = Get-PyVer $c.Exe $c.Pre
    if ($v -ge 311 -and $v -gt $bestVer) { $bestVer = $v; $best = @{ Exe = $c.Exe; Pre = $c.Pre; Ver = $v } }
  }
  return $best
}

# --- If a venv already exists but is too old, remove it so we can rebuild. ---
if (Test-Path $Python) {
  $cur = Get-PyVer $Python @()
  if ($cur -lt 311) {
    Write-Host "Existing .venv uses Python code $cur (< 3.11). Removing and recreating..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force $Venv
  }
}

# --- Create the venv with the newest 3.11+ we can find. ---
if (-not (Test-Path $Python)) {
  Write-Host "Looking for Python 3.11+ on this PC..." -ForegroundColor Cyan
  $base = Find-BasePython
  if (-not $base) {
    Write-Host ""
    Write-Host "No Python 3.11+ was found on this computer." -ForegroundColor Red
    Write-Host "A virtual environment cannot be newer than the Python installed on the machine," -ForegroundColor Red
    Write-Host "so please install Python 3.11 or newer (3.12 recommended):" -ForegroundColor Red
    Write-Host "  https://www.python.org/downloads/" -ForegroundColor Yellow
    Write-Host "  During setup, tick 'Add python.exe to PATH'." -ForegroundColor Yellow
    Write-Host "Then run this launcher again; it will detect the new Python automatically." -ForegroundColor Red
    Write-Host ""
    exit 1
  }
  $maj = [math]::Floor($base.Ver / 100); $min = $base.Ver % 100
  New-Item -ItemType Directory -Force -Path $VenvRoot | Out-Null
  Write-Host ("Using Python {0}.{1} to create venv at {2}  [{3} {4}]" -f $maj, $min, $Venv, $base.Exe, ($base.Pre -join ' ')) -ForegroundColor Cyan
  $mk = @($base.Pre) + @("-m", "venv", $Venv)
  & $base.Exe @mk
  if (-not (Test-Path $Python)) {
    Write-Host "Failed to create the virtual environment." -ForegroundColor Red
    exit 1
  }
}

# 2) Install dependencies (web server + core only; no mineru / torch / GROBID).
Write-Host "Installing dependencies (first run is slow, please wait)..." -ForegroundColor Cyan
& $Python -m ensurepip --upgrade
& $Python -m pip install -e ".[server]"

# 3) Make sure a .env exists (copy from .env.example if missing).
if (-not (Test-Path ".env")) {
  if (Test-Path ".env.example") { Copy-Item ".env.example" ".env" }
}

# 4) Prepare data directories.
New-Item -ItemType Directory -Force -Path "data" | Out-Null
New-Item -ItemType Directory -Force -Path "data\uploads" | Out-Null
New-Item -ItemType Directory -Force -Path "data\853-runs" | Out-Null
New-Item -ItemType Directory -Force -Path "data\library\originals" | Out-Null

# 5) Initialize the local database (SQLite; idempotent).
Write-Host "Initializing local database (SQLite)..." -ForegroundColor Cyan
& $Python -m litkb.cli init

# 6) Start the server and open the browser. The query string avoids stale cached pages.
$CacheBust = Get-Date -Format "yyyyMMddHHmmss"
$Url = "http://127.0.0.1:8000/ingest.html?v=$CacheBust"
Write-Host ""
Write-Host "litkb local is ready at: $Url" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop. Your data lives in LibKb-main\data\litkb.db" -ForegroundColor DarkGray
Write-Host ""
Start-Job -ScriptBlock { Start-Sleep -Seconds 3; Start-Process $using:Url } | Out-Null
& $Python -m uvicorn server:app --host 127.0.0.1 --port 8000
