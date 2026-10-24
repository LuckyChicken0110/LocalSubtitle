param([switch]$IncludeModels, [switch]$IncludeCuda)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskPython = Join-Path $taskRoot '.venv/Scripts/python.exe'
Push-Location $taskRoot
try {
    & $taskPython -m pytest -q
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed; no package built' }
    & $taskPython -m PyInstaller --noconfirm --distpath release --workpath build packaging/app.spec
    if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed' }
    $taskTarget = Join-Path $taskRoot 'release/LocalSubtitle'
    $taskMedia = Join-Path $taskTarget '_internal/media'
    New-Item -ItemType Directory -Force $taskMedia | Out-Null
    $taskVendor = Get-ChildItem (Join-Path $taskRoot 'resources/ffmpeg') -Directory | Select-Object -First 1
    if (-not $taskVendor) { throw 'FFmpeg shared build missing' }
    Get-ChildItem (Join-Path $taskVendor.FullName 'bin') -File | Where-Object { $_.Extension -eq '.dll' -or $_.Name -in @('ffmpeg.exe','ffprobe.exe') } | Copy-Item -Destination $taskMedia -Force
    $taskLicenses = Join-Path $taskTarget 'licenses'
    New-Item -ItemType Directory -Force $taskLicenses | Out-Null
    Copy-Item -LiteralPath (Join-Path $taskVendor.FullName 'LICENSE.txt') -Destination (Join-Path $taskLicenses 'FFmpeg-LICENSE.txt')
    Copy-Item -LiteralPath 'README.md','THIRD_PARTY_NOTICES.md','LICENSE','requirements-lock.txt' -Destination $taskTarget
    foreach ($taskDocument in @('使用说明.md','验证记录-2026-10-21.md','声音专项验证-2026-10-21.md','发声时标验证-2026-10-24.md')) {
        Copy-Item -LiteralPath (Join-Path $taskRoot "docs/$taskDocument") -Destination $taskTarget
    }
    & $taskPython tools/collect_licenses.py $taskLicenses
    if ($LASTEXITCODE -ne 0) { throw 'License collection failed' }
    if ($IncludeModels) {
        foreach ($taskModel in @('whisper-small','anime-whisper-int8','audio-events')) {
            $taskModelSource = Join-Path $taskRoot "resources/models/$taskModel"
            $taskModelTarget = Join-Path $taskTarget "resources/models/$taskModel"
            if (-not (Test-Path -LiteralPath $taskModelSource)) { throw "Missing model: $taskModel" }
            New-Item -ItemType Directory -Force $taskModelTarget | Out-Null
            # Explicit runtime/document allowlist: never copy download chunks or private evaluation media.
            Get-ChildItem -LiteralPath $taskModelSource -File | Where-Object {
                $_.Name -in @('config.json','model.bin','model_quantized.onnx','tokenizer.json','vocabulary.txt','vocabulary.json','preprocessor_config.json','source.json','README.md','LICENSE','LICENSE.txt')
            } | Copy-Item -Destination $taskModelTarget -Force
        }
    }
    if ($IncludeCuda) {
        foreach ($taskCudaComponent in @('cublas','cuda_runtime')) {
            $taskCudaSource = Join-Path $taskRoot "resources/cuda/nvidia/$taskCudaComponent/bin"
            $taskCudaTarget = Join-Path $taskTarget "resources/cuda/nvidia/$taskCudaComponent/bin"
            if (-not (Test-Path -LiteralPath $taskCudaSource)) { throw "Missing CUDA component: $taskCudaComponent" }
            New-Item -ItemType Directory -Force $taskCudaTarget | Out-Null
            Get-ChildItem -LiteralPath $taskCudaSource -Filter '*.dll' -File | Copy-Item -Destination $taskCudaTarget -Force
        }
        Get-ChildItem (Join-Path $taskRoot 'resources/cuda') -Directory -Filter '*.dist-info' | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination $taskLicenses -Recurse -Force
        }
    }
    & (Join-Path $taskMedia 'ffmpeg.exe') -version > (Join-Path $taskTarget 'ffmpeg-build.txt') 2>&1
    Write-Output "Portable package: $taskTarget"
} finally {
    Pop-Location
}
