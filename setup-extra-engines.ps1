param([string]$Root="D:\music_maker_studio",[switch]$SkipPiper,[switch]$SkipACE)
$ErrorActionPreference="Stop"
$Root=[IO.Path]::GetFullPath($Root)
New-Item -ItemType Directory -Force -Path $Root | Out-Null
if (-not $SkipPiper) {
    $python=Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $python)) { throw "Run install.bat first." }
    & $python -m pip install "piper-tts>=1.3,<2" "requests>=2.31,<3"
    if ($LASTEXITCODE -ne 0) { throw "Piper dependency install failed." }
    $voices=Join-Path $Root "piper-voices"
    New-Item -ItemType Directory -Force -Path $voices | Out-Null
    foreach ($voice in @("hu_HU-anna-medium","hu_HU-berta-medium","hu_HU-imre-medium")) {
        & $python -m piper.download_voices --data-dir $voices $voice
        if ($LASTEXITCODE -ne 0) { throw "Voice download failed: $voice" }
    }
}
if (-not $SkipACE) {
    $ace=Join-Path $Root "ACE-Step-1.5"
    if (-not (Test-Path (Join-Path $ace "pyproject.toml"))) {
        if (Test-Path $ace) { throw "Existing ACE-Step folder is incomplete: $ace" }
        & git clone https://github.com/ace-step/ACE-Step-1.5.git $ace
        if ($LASTEXITCODE -ne 0) { throw "ACE-Step clone failed." }
    }
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        & winget install --id astral-sh.uv --exact --accept-package-agreements --accept-source-agreements
        $env:Path=[Environment]::GetEnvironmentVariable("Path","Machine")+";"+[Environment]::GetEnvironmentVariable("Path","User")
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) { throw "uv not visible. Open a new PowerShell and rerun with -SkipPiper." }
    }
    Push-Location $ace
    try {
        & uv sync
        if ($LASTEXITCODE -ne 0) { throw "ACE-Step dependencies failed. Consult upstream Windows installation docs." }
    } finally { Pop-Location }
    Write-Host "ACE-Step installed. Start the API using start-ace.bat. Model weights may download on first launch."
}
Write-Host "Setup finished."
