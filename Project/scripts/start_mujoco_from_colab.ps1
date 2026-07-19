param(
    [string]$ConnectionFile,
    [int]$Port = 8080,
    [int]$WaitSeconds = 1800,
    [switch]$DeleteConnectionFile
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot ".venv-mujoco\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "MuJoCo Python을 찾을 수 없습니다: $python"
}

if ([string]::IsNullOrWhiteSpace($ConnectionFile)) {
    $downloads = Join-Path ([Environment]::GetFolderPath("UserProfile")) "Downloads"
    Write-Host "[auto] Colab 연결 파일을 기다립니다: $downloads"
    $deadline = (Get-Date).AddSeconds($WaitSeconds)
    do {
        $candidate = Get-ChildItem -LiteralPath $downloads -Filter "qwen_esa_connection*.json" -File -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTime -Descending |
            Select-Object -First 1
        if ($candidate) {
            $ConnectionFile = $candidate.FullName
            break
        }
        Start-Sleep -Seconds 2
    } while ((Get-Date) -lt $deadline)
}

if ([string]::IsNullOrWhiteSpace($ConnectionFile) -or -not (Test-Path -LiteralPath $ConnectionFile -PathType Leaf)) {
    throw "qwen_esa_connection.json을 찾지 못했습니다. Colab에서 4번 셀까지 실행하세요."
}

$connection = Get-Content -LiteralPath $ConnectionFile -Raw -Encoding UTF8 | ConvertFrom-Json
if ($connection.protocol_version -ne "1.0") {
    throw "지원하지 않는 연결 파일 버전입니다."
}
if ([string]::IsNullOrWhiteSpace($connection.endpoint) -or
    -not $connection.endpoint.StartsWith("https://")) {
    throw "연결 파일의 endpoint가 올바르지 않습니다."
}
if ([string]::IsNullOrWhiteSpace($connection.api_key)) {
    throw "연결 파일에 API key가 없습니다."
}

$healthUrl = $connection.endpoint.TrimEnd("/") + "/health"
Write-Host "[auto] 실제 Qwen endpoint 확인 중: $healthUrl"
$health = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 30
if ($health.status -ne "ok" -or -not $health.model_loaded) {
    throw "원격 Qwen 모델이 준비되지 않았습니다: $($health | ConvertTo-Json -Compress)"
}
Write-Host "[auto] Qwen 모델 준비 완료: $($connection.model)"

$env:QWEN_ESA_ENDPOINT = [string]$connection.endpoint
$env:QWEN_ESA_API_KEY = [string]$connection.api_key
if ($DeleteConnectionFile) {
    Remove-Item -LiteralPath $ConnectionFile -Force
    Write-Host "[auto] 인증 정보 파일을 삭제했습니다."
}

$existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($existing) {
    throw "포트 $Port 를 이미 다른 프로세스가 사용 중입니다. 기존 웹 서버를 종료하세요."
}

$arguments = @("scripts\serve_mujoco_web.py", "--port", [string]$Port)
$server = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $projectRoot -NoNewWindow -PassThru
try {
    $localUrl = "http://127.0.0.1:$Port"
    $ready = $false
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        if ($server.HasExited) {
            throw "로컬 MuJoCo 웹 서버가 시작 중 종료됐습니다 (exit=$($server.ExitCode))."
        }
        try {
            $null = Invoke-RestMethod -Uri "$localUrl/api/state" -TimeoutSec 2
            $ready = $true
            break
        } catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if (-not $ready) {
        throw "로컬 웹 서버가 30초 안에 준비되지 않았습니다."
    }
    Write-Host "[auto] 브라우저를 엽니다: $localUrl"
    Start-Process $localUrl
    Write-Host "[auto] 종료하려면 이 창에서 Ctrl+C를 누르세요."
    Wait-Process -Id $server.Id
} finally {
    if (-not $server.HasExited) {
        Stop-Process -Id $server.Id -Force
    }
}
