param([string]$Root = "D:\music_maker_studio", [switch]$SkipDiffSinger, [switch]$SkipOpenUtau, [switch]$SkipVocoders)
$ErrorActionPreference = 'Stop'
$Root = [IO.Path]::GetFullPath($Root)
New-Item -ItemType Directory -Force -Path $Root | Out-Null
if (-not $SkipDiffSinger) {
    $ds = Join-Path $Root "DiffSinger"
    if (-not (Test-Path (Join-Path $ds "scripts\infer.py"))) {
        if (Test-Path $ds) { throw "DiffSinger folder exists but does not contain scripts/infer.py: $ds" }
        & git clone https://github.com/openvpi/DiffSinger.git $ds
        if ($LASTEXITCODE -ne 0) { throw "Git clone failed" }
    }
    $python = Join-Path $ds ".venv\Scripts\python.exe"
    if (-not (Test-Path $python)) {
        & py -3.12 -m venv (Join-Path $ds ".venv")
        if ($LASTEXITCODE -ne 0) { throw "Python 3.12 required." }
    }
    & $python -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
    & $python -m pip install -r (Join-Path $ds "requirements.txt")
    if ($LASTEXITCODE -ne 0) { throw "DiffSinger dependencies failed" }
    Push-Location $ds
    try {
        & $python scripts/infer.py --help
        if ($LASTEXITCODE -ne 0) { throw "DiffSinger CLI check failed" }
    } finally { Pop-Location }
    New-Item -ItemType Directory -Force -Path (Join-Path $ds "checkpoints") | Out-Null
    Write-Host "DiffSinger installed; install trusted acoustic/variance checkpoints and model-compatible vocoder separately. For GPU install the NVIDIA-compatible PyTorch wheel according to pytorch.org."
}
if (-not $SkipOpenUtau) {
    $ou = Join-Path $Root "OpenUtau"
    if (-not (Get-ChildItem -Path $ou -Filter OpenUtau.exe -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1)) {
        $zip = Join-Path $Root "OpenUtau-win-x64.zip"
        Invoke-WebRequest -UseBasicParsing -Uri "https://github.com/stakira/OpenUtau/releases/latest/download/OpenUtau-win-x64.zip" -OutFile $zip
        Expand-Archive -LiteralPath $zip -DestinationPath $ou -Force
    }
    Write-Host "OpenUtau folder: $ou"
}
if (-not $SkipVocoders) {
    $dest = Join-Path $Root "vocoders"
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
    $releases = Invoke-RestMethod -Uri "https://api.github.com/repos/openvpi/vocoders/releases?per_page=30" -Headers @{"User-Agent"="MusicMaker-local-setup"}
    $assets = @($releases | ForEach-Object { $_.assets } | Where-Object { $_.name -like "*.oudep" } | Sort-Object name -Unique)
    if ($assets.Count -eq 0) { Write-Warning "No .oudep found. See https://github.com/openvpi/vocoders/releases" }
    else {
        $assets | Select-Object name,browser_download_url | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $dest "available-packages.json")
        $assets | ForEach-Object { Write-Host $_.name }
        Write-Host "OpenUtau packages listed in $dest\available-packages.json. Download/install only the package required by your voicebank."
        Write-Host "Many community vocoders have noncommercial restrictions. Check licenses."
    }
}
Write-Host "Engine setup complete. A compatible licensed voicebank is still required."
