<#
.SYNOPSIS
  Chạy demo fin-ocrfix: máy chủ mô hình (FastAPI) + giao diện (Next.js), rồi mở trình duyệt.

.EXAMPLE
  .\demo\start.ps1                 # chạy bản production, nạp sẵn 2 model BARTpho
  .\demo\start.ps1 -Dev            # chế độ phát triển (tự tải lại khi sửa code giao diện)
  .\demo\start.ps1 -Rebuild        # build lại giao diện trước khi chạy
  .\demo\start.ps1 -Preload ""     # không nạp sẵn model nào

  Bấm Ctrl+C để tắt cả hai máy chủ.
#>
param(
    [switch]$Dev,
    [switch]$Rebuild,
    [string]$Preload = "bmd1905/vietnamese-correction-v2,nrl-ai/vn-spell-correction-small",
    [int]$ApiPort = 8000,
    [int]$WebPort = 3000,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$WebDir = Join-Path $PSScriptRoot "web"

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

if (-not (Test-Path (Join-Path $WebDir "node_modules"))) {
    Write-Host "Cài thư viện giao diện (npm install)…"
    Push-Location $WebDir; npm install; $ok = $?; Pop-Location
    if (-not $ok) { Write-Host "npm install lỗi." -ForegroundColor Red; exit 1 }
}

if (-not $Dev -and ($Rebuild -or -not (Test-Path (Join-Path $WebDir ".next\BUILD_ID")))) {
    Write-Host "Build giao diện (npm run build)…"
    Push-Location $WebDir; npm run build; $ok = $?; Pop-Location
    if (-not $ok) { Write-Host "Build lỗi." -ForegroundColor Red; exit 1 }
}

$env:PYTHONIOENCODING = "utf-8"
$env:DEMO_API_URL = "http://127.0.0.1:$ApiPort"

$apiArgs = @("demo/api/app.py", "--port", "$ApiPort")
if ($Preload) { $apiArgs += @("--preload", $Preload) }
$webScript = if ($Dev) { "dev" } else { "start" }

$api = $null; $web = $null
try {
    Write-Host "Khởi động máy chủ mô hình ở http://127.0.0.1:$ApiPort …"
    $api = Start-Process -FilePath $Python -ArgumentList $apiArgs -WorkingDirectory $RepoRoot -NoNewWindow -PassThru

    $ready = $false
    for ($i = 0; $i -lt 120 -and -not $api.HasExited; $i++) {
        try { Invoke-RestMethod "http://127.0.0.1:$ApiPort/api/health" -TimeoutSec 2 | Out-Null; $ready = $true; break }
        catch { Start-Sleep -Milliseconds 500 }
    }
    if (-not $ready) { throw "Máy chủ mô hình không khởi động được. Xem lỗi ở trên (thiếu thư viện? chạy: pip install -r requirements.txt)." }

    Write-Host "Khởi động giao diện ở http://localhost:$WebPort …"
    $web = Start-Process -FilePath "npm.cmd" -ArgumentList @("run", $webScript, "--", "-p", "$WebPort") `
        -WorkingDirectory $WebDir -NoNewWindow -PassThru

    for ($i = 0; $i -lt 120 -and -not $web.HasExited; $i++) {
        try { Invoke-WebRequest "http://127.0.0.1:$WebPort/" -UseBasicParsing -TimeoutSec 2 | Out-Null; break }
        catch { Start-Sleep -Milliseconds 500 }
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
    Write-Host "Đã tắt demo."
}
