$ErrorActionPreference = 'Stop'
$appPath = Join-Path $PSScriptRoot 'app.py'
$pythonPath = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$ports = @(7862,8501)
$listeners = @(Get-NetTCPConnection -LocalPort $ports -State Listen -ErrorAction SilentlyContinue)
if ($listeners.Count -eq 0) {
    Write-Host "AI Producer: neither port 7862 nor 8501 is listening."
    exit 0
}
foreach ($ownerId in @($listeners.OwningProcess | Sort-Object -Unique)) {
    $proc = Get-CimInstance Win32_Process -Filter "ProcessId = $ownerId" -ErrorAction SilentlyContinue
    if (-not $proc) { continue }
    $cmd = [string]$proc.CommandLine
    $isStreamlit = $cmd -match '(?i)streamlit' -and $cmd -match '(?i)app\.py'
    $isProject = $cmd.IndexOf($appPath, [StringComparison]::OrdinalIgnoreCase) -ge 0 -or $cmd.IndexOf($pythonPath, [StringComparison]::OrdinalIgnoreCase) -ge 0
    if (-not ($isStreamlit -and $isProject)) {
        Write-Warning "Skipping unverified process PID $ownerId. No unrelated process will be stopped."
        Write-Host $cmd
        continue
    }
    $current = Get-CimInstance Win32_Process -Filter "ProcessId = $ownerId" -ErrorAction SilentlyContinue
    $stillListening = @(Get-NetTCPConnection -LocalPort $ports -State Listen -ErrorAction SilentlyContinue | Where-Object OwningProcess -eq $ownerId)
    if (-not $current -or $current.CreationDate -ne $proc.CreationDate -or $stillListening.Count -eq 0) { continue }
    Stop-Process -Id $ownerId -ErrorAction Stop
    Write-Host "Stopped AI Producer PID $ownerId."
}
Start-Sleep -Milliseconds 500
foreach ($port in $ports) {
    if (@(Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue).Count) {
        Write-Warning "Port $port remains occupied. Check the process above."
    } else { Write-Host "Port $port is free." }
}
