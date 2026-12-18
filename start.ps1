$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..."
$BackProc = Start-Process -FilePath "$Root\backend\.venv\Scripts\uvicorn.exe" `
    -ArgumentList "main:app", "--host", "127.0.0.1", "--port", "8000", "--reload" `
    -WorkingDirectory "$Root\backend" -PassThru -NoNewWindow

Write-Host "Starting Vite frontend on http://127.0.0.1:5173 ..."
try {
    Set-Location "$Root\frontend"
    npm run dev -- --host 127.0.0.1
} finally {
    if ($BackProc -and -not $BackProc.HasExited) {
        Stop-Process -Id $BackProc.Id -Force -ErrorAction SilentlyContinue
    }
}
