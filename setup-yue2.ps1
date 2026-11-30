param(
    [string]$InstallDir = "D:\music_maker_studio\yue2.cpp",
    [ValidateSet("CUDA","Vulkan","CPU")][string]$Backend = "CUDA",
    [ValidateSet("Q5_K_M","Q6_K","Q8_0","BF16")][string]$Quant = "Q5_K_M",
    [switch]$SkipBuild
)
$ErrorActionPreference = "Stop"
# Explicit installer only: nothing is downloaded or compiled by normal app startup.
function Run-Checked([string]$Program,[string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Program failed ($LASTEXITCODE)." }
}
$InstallDir = [IO.Path]::GetFullPath($InstallDir)
$drive = Get-PSDrive -Name ([IO.Path]::GetPathRoot($InstallDir).Substring(0,1))
$need = if ($Quant -eq "BF16") { 14GB } else { 8GB }
if ($drive.Free -lt $need) { throw "At least $([math]::Round($need/1GB)) GiB free is recommended on the installation drive before setup." }
if (!(Get-Command git -ErrorAction SilentlyContinue)) { throw "Install Git for Windows first." }
if (!(Test-Path (Join-Path $InstallDir ".git"))) {
    if ((Test-Path $InstallDir) -and (Get-ChildItem -LiteralPath $InstallDir -Force | Select-Object -First 1)) { throw "Choose an empty installation directory; existing files will not be overwritten." }
    New-Item -ItemType Directory -Force -Path (Split-Path $InstallDir) | Out-Null
    Run-Checked "git" @("clone","--recurse-submodules","https://github.com/ServeurpersoCom/yue2.cpp.git",$InstallDir)
}
Push-Location $InstallDir
try {
    Run-Checked "git" @("submodule","update","--init","--recursive")
    if (!$SkipBuild) {
        $vswhere = Join-Path ([Environment]::GetEnvironmentVariable("ProgramFiles(x86)")) "Microsoft Visual Studio\Installer\vswhere.exe"
        if (!(Test-Path $vswhere)) { throw "Install Visual Studio Build Tools with Desktop development with C++." }
        $vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if (!$vs) { throw "MSVC C++ build tools not found." }
        $vcvars = Join-Path $vs "VC\Auxiliary\Build\vcvars64.bat"
        $cmake = Get-Command cmake -ErrorAction SilentlyContinue
        $cmakePath = if ($cmake) { $cmake.Source } else { Join-Path $vs "Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe" }
        if (!(Test-Path $cmakePath)) { throw "CMake not found." }
        if ($Backend -eq "CUDA" -and !(Get-Command nvcc -ErrorAction SilentlyContinue) -and !$env:CUDA_PATH) { throw "Install the NVIDIA CUDA Toolkit (not just the driver), or select -Backend CPU." }
        $flags = switch ($Backend) {
            "CUDA"   { "-DGGML_CUDA=ON -DGGML_VULKAN=OFF -DCMAKE_CUDA_ARCHITECTURES=75" }
            "Vulkan" { "-DGGML_CUDA=OFF -DGGML_VULKAN=ON" }
            "CPU"    { "-DGGML_CUDA=OFF -DGGML_VULKAN=OFF" }
        }
        # Use the installed VS toolchain; do not delete any existing build directory.
        $cmdfile = Join-Path $env:TEMP ("yue2-build-"+[guid]::NewGuid().ToString("N")+".cmd")
        try {
            @(
                '@echo off',
                ('call "'+$vcvars+'" || exit /b 1'),
                ('"'+$cmakePath+'" -S . -B build -G "Ninja Multi-Config" '+$flags+' || exit /b 1'),
                ('"'+$cmakePath+'" --build build --config Release -j 4 || exit /b 1')
            ) | Set-Content -LiteralPath $cmdfile -Encoding ASCII
            Run-Checked "cmd.exe" @("/d","/c",$cmdfile)
        } finally { Remove-Item -LiteralPath $cmdfile -ErrorAction SilentlyContinue }
    }
    $modelDir=Join-Path $InstallDir "models"
    New-Item -ItemType Directory -Force -Path $modelDir | Out-Null
    foreach($name in @("YuE2-3B-$Quant.gguf","YuE2-Vae-F32.gguf")) {
        $target=Join-Path $modelDir $name
        if ((Test-Path $target) -and (Get-Item $target).Length -gt 100MB) { Write-Host "Already present: $name"; continue }
        $part="$target.part"
        $uri="https://huggingface.co/Serveurperso/YuE2-GGUF/resolve/main/$name"
        Run-Checked "curl.exe" @("--location","--fail","--retry","2","--continue-at","-","--output",$part,$uri)
        if ((Get-Item $part).Length -lt 100MB) { throw "Incomplete download: $name" }
        Move-Item -LiteralPath $part -Destination $target -Force
    }
    Write-Host "YuE2 setup complete. Select the same folder and quantization in the YuE2 tab."
} finally { Pop-Location }
