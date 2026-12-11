param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8787,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    throw "Virtual environment not found at $py"
}

if (-not $NoBrowser) {
    Start-Process "http://$($BindHost):$Port"
}

& $py -m uvicorn app.main:app --host $BindHost --port $Port
