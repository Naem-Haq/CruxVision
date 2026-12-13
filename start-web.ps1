param(
    [string]$Address = "127.0.0.1",
    [int]$Port = 8000,
    [string]$Certificate,
    [string]$Key
)
$ErrorActionPreference = "Stop"
if ([bool]$Certificate -ne [bool]$Key) { throw "Supply both Certificate and Key for HTTPS." }
$previousHosts = $env:CRUX_HOSTS
Push-Location $PSScriptRoot
try {
    $env:CRUX_HOSTS = $Address
    $scheme = "http"
    $options = @("--host", $Address, "--port", $Port, "--ws-max-size", "8388616")
    if ($Certificate) {
        $scheme = "https"
        $options += @("--ssl-certfile", $Certificate, "--ssl-keyfile", $Key)
    }
    if (!(Test-Path frontend/dist/index.html)) { throw "Run npm.cmd --prefix frontend ci and npm.cmd --prefix frontend run build first." }
    $url = "${scheme}://${Address}:$Port"
    $existingTitle = $null
    try {
        $existingTitle = (Invoke-RestMethod "$url/openapi.json" -TimeoutSec 2).info.title
    } catch {
        # A fresh launch normally has no listener yet.
    }
    if ($existingTitle -ceq "CruxVision") {
        Write-Host "CruxVision is already running. Open $url"
        return
    }
    Write-Host "Open $url"
    & .\.venv\Scripts\python.exe -m uvicorn webapp.main:app @options
    if ($LASTEXITCODE) { throw "CruxVision exited with code $LASTEXITCODE" }
} finally {
    $env:CRUX_HOSTS = $previousHosts
    Pop-Location
}
