# Build burrowlm.dll for Windows and copy it next to the C# binding.
# Needs Visual Studio 2022 (C++ workload) and CMake.
#
#   .\scripts\build-windows.ps1                    # CPU only (runs everywhere)
#   .\scripts\build-windows.ps1 -Backend vulkan    # + GPU via Vulkan (AMD/Intel/NVIDIA), needs Vulkan SDK
#   .\scripts\build-windows.ps1 -Backend cuda      # + NVIDIA GPU via CUDA, needs CUDA Toolkit
#   .\scripts\build-windows.ps1 -Arch ARM64        # Snapdragon / Windows on Arm
param(
    [ValidateSet("cpu", "vulkan", "cuda")] [string] $Backend = "cpu",
    [ValidateSet("x64", "ARM64")] [string] $Arch = "x64"
)
$ErrorActionPreference = "Stop"

$Root  = Split-Path -Parent $PSScriptRoot
$Build = Join-Path $Root "build-win-$Arch-$Backend"

$flags = @(
    "-DCMAKE_BUILD_TYPE=Release",
    "-DBRW_BUILD_SHARED=ON",
    "-DGGML_NATIVE=OFF",      # portable binary; do not tune for the build machine
    "-DGGML_OPENMP=OFF"
)
switch ($Backend) {
    "vulkan" { $flags += "-DGGML_VULKAN=ON" }
    "cuda"   { $flags += "-DGGML_CUDA=ON" }
}

cmake -S $Root -B $Build -G "Visual Studio 17 2022" -A $Arch @flags
cmake --build $Build --config Release --parallel

$rid  = if ($Arch -eq "ARM64") { "win-arm64" } else { "win-x64" }
$dest = Join-Path $Root "bindings\csharp\BurrowLM\runtimes\$rid\native"
New-Item -ItemType Directory -Force -Path $dest | Out-Null
Copy-Item (Join-Path $Build "Release\burrowlm.dll") $dest -Force
Write-Host "==> $dest\burrowlm.dll"
Write-Host "    burrowlm-cli.exe and burrowlm-tests.exe are in $Build\Release"
if ($Backend -eq "cuda") {
    Write-Host "    Ship cudart64_*.dll and cublas64_*.dll from the CUDA Toolkit with your app."
}
