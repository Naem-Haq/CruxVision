param([switch]$Cpu)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (!(Test-Path .venv/Scripts/python.exe)) {
        py -3.12 -m venv .venv
        if ($LASTEXITCODE) { throw 'Python 3.12 environment creation failed.' }
    }
    $python = '.\.venv\Scripts\python.exe'
    $torch = if ($Cpu) { 'cpu' } else { 'cu128' }
    & $python -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$torch"
    if ($LASTEXITCODE) { throw 'PyTorch installation failed.' }
    & $python -m pip install -r requirements-web.txt
    if ($LASTEXITCODE) { throw 'Python dependency installation failed.' }
    & $python -m pip check
    if ($LASTEXITCODE) { throw 'Python dependency check failed.' }
    npm.cmd --prefix frontend ci
    if ($LASTEXITCODE) { throw 'Frontend dependency installation failed.' }
    npm.cmd --prefix frontend run build
    if ($LASTEXITCODE) { throw 'Frontend build failed.' }
    & $python -c "from webapp.main import app, health; print(app.title, health())"
    if ($LASTEXITCODE) { throw 'FastAPI import failed.' }
    if (!(Test-Path runs/holds/weights/best.pt)) {
        Write-Warning 'Copy the trained checkpoint to runs/holds/weights/best.pt for hold detection.'
    }
    Write-Host 'Launch with .\start-web.ps1'
} finally {
    Pop-Location
}
