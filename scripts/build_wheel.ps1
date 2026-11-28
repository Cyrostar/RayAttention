<#
.SYNOPSIS
  Reproducible Windows Stable-ABI (`cp310-abi3`) CUDA wheel builder for `ray_attn` (`SM80`, `SM89`, `SM90`, `SM100a`, `SM120a`).
.DESCRIPTION
  Compiles a PEP-384 / PEP-427 Stable-ABI binary wheel tagged with CUDA + PyTorch provenance
  (`ray_attn-<ver>+cu<CUDA>torch<TORCH>-cp310-abi3-win_amd64.whl`), cleans intermediate `build/`
  and `*.egg-info/` directories, and optionally writes `SHA256SUMS.txt` + `BUILD_INFO.txt` manifests.
#>
param(
    [string]$OutputDir = "",
    [string]$PythonExe = "",
    [string]$ArchList = "",
    [switch]$NoLocalVersion,
    [switch]$WriteMetadata
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if (-not $OutputDir) {
    $OutputDir = Join-Path $RepoRoot "dist"
    $WriteMetadata = $true
}
New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null
$OutputDir = (Resolve-Path $OutputDir).Path

# Auto-resolve Python executable (explicit arg -> $env:PYTHON_EXE -> PATH)
if (-not $PythonExe) {
    if ($env:PYTHON_EXE -and (Test-Path -LiteralPath $env:PYTHON_EXE)) {
        $PythonExe = $env:PYTHON_EXE
    } else {
        $PythonExe = "python"
    }
}

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
if ($env:VSCMD_ARG_TGT_ARCH -or $env:VCINSTALLDIR) {
    if (-not $env:DISTUTILS_USE_SDK) { $env:DISTUTILS_USE_SDK = "1" }
    if (-not $env:MSSdk) { $env:MSSdk = "1" }
}
if ($ArchList) {
    $env:TORCH_CUDA_ARCH_LIST = $ArchList
}
if ($NoLocalVersion) {
    $env:RAY_ATTN_NO_LOCAL_VERSION = "1"
}

Write-Host "[ray_attn] Building cp310-abi3 wheel from $RepoRoot -> $OutputDir"
Write-Host "[ray_attn] Python: $PythonExe | TORCH_CUDA_ARCH_LIST=$($env:TORCH_CUDA_ARCH_LIST)"

& $PythonExe -m pip wheel $RepoRoot --no-build-isolation --no-deps -w $OutputDir
if ($LASTEXITCODE -ne 0) {
    throw "pip wheel failed with exit code $LASTEXITCODE"
}

# Clean ephemeral setuptools/Ninja staging folders inside repository root
foreach ($rel in @("build", "ray_attn.egg-info")) {
    $p = Join-Path $RepoRoot $rel
    if (Test-Path -LiteralPath $p) {
        Remove-Item -Recurse -Force -LiteralPath $p
    }
}

if ($WriteMetadata) {
    $Wheels = Get-ChildItem -LiteralPath $OutputDir -Filter "ray_attn-*.whl" | Sort-Object Name
    $SumLines = foreach ($w in $Wheels) {
        $h = (Get-FileHash -LiteralPath $w.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
        "$h  $($w.Name)"
    }
    $SumPath = Join-Path $OutputDir "SHA256SUMS.txt"
    [System.IO.File]::WriteAllLines($SumPath, $SumLines, [System.Text.UTF8Encoding]::new($false))

    $PyInfo = & $PythonExe -c "import platform, torch; print(f'Python={platform.python_version()} (ABI=cp310-abi3) | Torch={torch.__version__} | CUDA={torch.version.cuda}')"
    $GitSha = "unknown"
    try {
        $GitCmd = if ($env:GIT_EXECUTABLE -and (Test-Path -LiteralPath $env:GIT_EXECUTABLE)) { $env:GIT_EXECUTABLE } else { "git" }
        $GitSha = (& $GitCmd -C $RepoRoot rev-parse --short HEAD).Trim()
    } catch {}

    $WheelNames = ($Wheels | ForEach-Object { $_.Name }) -join ", "
    $InfoLines = @(
        "Package             : ray-attn",
        "Artifacts           : $WheelNames",
        "Git Commit          : $GitSha",
        "Toolchain           : $PyInfo",
        "TORCH_CUDA_ARCH_LIST: $(if ($env:TORCH_CUDA_ARCH_LIST) { $env:TORCH_CUDA_ARCH_LIST } else { 'auto-detected native SM' })",
        "Built At (UTC)      : $((Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ'))"
    )
    $InfoPath = Join-Path $OutputDir "BUILD_INFO.txt"
    [System.IO.File]::WriteAllLines($InfoPath, $InfoLines, [System.Text.UTF8Encoding]::new($false))
    Write-Host "[ray_attn] Wrote $SumPath and $InfoPath"
}

Write-Host "[ray_attn] Wheel build completed successfully."
