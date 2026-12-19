# Chạy PaddleOCR, backend và frontend: .\demo\start.ps1 [-Dev] [-Rebuild] [-Check]
param(
    [switch]$Dev,
    [switch]$Rebuild,
    [switch]$Check,
    [string]$Preload = "byt5-base-ocr",
    [int]$ApiPort = 8000,
    [int]$WebPort = 3000,
    [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
if (-not $Python) {
    $venvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    $Python = if (Test-Path $venvPython) { $venvPython } else { "python" }
}
& $Python -c "import fastapi, uvicorn, multipart, pymupdf" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "$Python thiếu thư viện demo. Chạy: `"$Python`" -m pip install -r requirements.txt" -ForegroundColor Red
    exit 1
}
$WebDir = Join-Path $PSScriptRoot "web"
$LogDir = Join-Path $PSScriptRoot ".logs"
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null

function Test-PortBusy([int]$Port) {
    return $null -ne (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue)
}

function Stop-Tree($Proc) {
    if ($Proc -and -not $Proc.HasExited) {
        # /T: tắt cả tiến trình con (npm -> node), tránh để lại máy chủ chiếm cổng.
        & taskkill.exe /PID $Proc.Id /T /F 2>$null | Out-Null
    }
}

foreach ($port in @($ApiPort, $WebPort)) {
    if (Test-PortBusy $port) {
        $owner = (Get-NetTCPConnection -LocalPort $port -State Listen | Select-Object -First 1).OwningProcess
        Write-Host "Cổng $port đang bị tiến trình PID $owner dùng. Tắt nó (taskkill /PID $owner /T /F) hoặc đổi cổng bằng -ApiPort / -WebPort." -ForegroundColor Red
        exit 1
    }
}

$lockFile = Join-Path $WebDir "package-lock.json"
$installed = Join-Path $WebDir "node_modules\.package-lock.json"
if (-not (Test-Path $installed) -or (Get-Item $lockFile).LastWriteTime -gt (Get-Item $installed).LastWriteTime) {
    Write-Host "Cài thư viện giao diện (npm ci)…"
    Push-Location $WebDir; npm.cmd ci; $ok = $?; Pop-Location
    if (-not $ok) { Write-Host "npm ci lỗi." -ForegroundColor Red; exit 1 }
}

$buildId = Join-Path $WebDir ".next\BUILD_ID"
$inputs = @("app", "components", "lib", "package-lock.json", "next.config.ts", "tsconfig.json") | ForEach-Object { Join-Path $WebDir $_ }
$stale = (Test-Path $buildId) -and ($null -ne (@(Get-Item $inputs -ErrorAction SilentlyContinue) + @(Get-ChildItem $inputs -Recurse -ErrorAction SilentlyContinue) |
    Where-Object { $_.LastWriteTime -gt (Get-Item $buildId).LastWriteTime } | Select-Object -First 1))
if (-not $Dev -and ($Rebuild -or $stale -or -not (Test-Path $buildId))) {
    Write-Host "Build giao diện (npm run build)…"
    Push-Location $WebDir; npm.cmd run build; $ok = $?; Pop-Location
    if (-not $ok) { Write-Host "Build lỗi." -ForegroundColor Red; exit 1 }
}

$env:PYTHONIOENCODING = "utf-8"
$env:DEMO_API_URL = "http://127.0.0.1:$ApiPort"

$apiArgs = @("demo/api/app.py", "--port", "$ApiPort")
if ($Preload) { $apiArgs += @("--preload", $Preload) }
$webScript = if ($Dev) { "dev" } else { "start" }

$api = $null; $web = $null; $paddle = $null
try {
    $paddlePython = Join-Path $RepoRoot ".venv-paddle\Scripts\python.exe"
    if (-not (Test-Path $paddlePython)) {
        Write-Host "Thiếu PaddleOCR (.venv-paddle): Workbench sẽ dùng bộ OCR dự phòng. Chạy: `"$Python`" tools/setup.py" -ForegroundColor Yellow
    } elseif (-not (Test-PortBusy 8010)) {
        Write-Host "Khởi động PaddleOCR worker ở http://127.0.0.1:8010 …"
        $env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = "True"
        $paddle = Start-Process -FilePath $paddlePython -ArgumentList @("src/fin2/paddle_worker.py", "--port", "8010") `
            -WorkingDirectory $RepoRoot -WindowStyle Hidden -PassThru `
            -RedirectStandardOutput (Join-Path $LogDir "paddle.log") -RedirectStandardError (Join-Path $LogDir "paddle-error.log")
        for ($i = 0; $i -lt 120 -and -not $paddle.HasExited; $i++) {
            try { Invoke-RestMethod "http://127.0.0.1:8010/health" -TimeoutSec 2 | Out-Null; break }
            catch { Start-Sleep -Seconds 1 }
        }
        if ($paddle.HasExited) { Write-Host "PaddleOCR worker dừng. Xem demo/.logs/paddle-error.log." -ForegroundColor Yellow }
    }
    Write-Host "Khởi động máy chủ mô hình ở http://127.0.0.1:$ApiPort …"
    $api = Start-Process -FilePath $Python -ArgumentList $apiArgs -WorkingDirectory $RepoRoot `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $LogDir "api.log") `
        -RedirectStandardError (Join-Path $LogDir "api-error.log")

    $ready = $false
    for ($i = 0; $i -lt 120 -and -not $api.HasExited; $i++) {
        try { Invoke-RestMethod "http://127.0.0.1:$ApiPort/api/health" -TimeoutSec 2 | Out-Null; $ready = $true; break }
        catch { Start-Sleep -Milliseconds 500 }
    }
    if (-not $ready) { throw "Máy chủ mô hình không khởi động được. Xem demo/.logs/api-error.log." }

    Write-Host "Khởi động giao diện ở http://localhost:$WebPort …"
    $web = Start-Process -FilePath "npm.cmd" -ArgumentList @("run", $webScript, "--", "-p", "$WebPort") `
        -WorkingDirectory $WebDir -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $LogDir "web.log") `
        -RedirectStandardError (Join-Path $LogDir "web-error.log")

    $webReady = $false
    for ($i = 0; $i -lt 120 -and -not $web.HasExited; $i++) {
        try { Invoke-WebRequest "http://127.0.0.1:$WebPort/" -UseBasicParsing -TimeoutSec 2 | Out-Null; $webReady = $true; break }
        catch { Start-Sleep -Milliseconds 500 }
    }
    if (-not $webReady) { throw "Giao diện không khởi động được. Xem demo/.logs/web-error.log." }
    if ($Check) {
        Write-Host "API và giao diện đã sẵn sàng; kết thúc kiểm tra khởi động." -ForegroundColor Green
        return
    }
    Start-Process "http://localhost:$WebPort"
    Write-Host "Demo đang chạy. Bấm Ctrl+C để tắt." -ForegroundColor Green

    while (-not $api.HasExited -and -not $web.HasExited) { Start-Sleep -Seconds 1 }
    if ($api.HasExited) { Write-Host "Máy chủ mô hình đã dừng." -ForegroundColor Yellow }
    if ($web.HasExited) { Write-Host "Giao diện đã dừng." -ForegroundColor Yellow }
}
finally {
    Stop-Tree $web
    Stop-Tree $api
    Stop-Tree $paddle
    Write-Host "Đã tắt demo."
}
