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
    & $taskPython -c "import shutil, sys; from pathlib import Path; src, dst = Path(sys.argv[1]), Path(sys.argv[2]); p = src / '\u4f7f\u7528\u8bf4\u660e.md'; p.is_file() and shutil.copy2(p, dst / p.name)" (Join-Path $taskRoot 'docs') $taskTarget
    if ($LASTEXITCODE -ne 0) { throw 'Document copy failed' }
    & $taskPython tools/collect_licenses.py $taskLicenses
    if ($LASTEXITCODE -ne 0) { throw 'License collection failed' }
    if ($IncludeModels) {
        # Curated active models only (superseded whisper-small/large-v3/turbo, anime-int8, and MRX are excluded).
        $taskActiveModels = @('whisper-large-v2','anime-whisper-fp16','audio-events','bandit-v2')
        foreach ($taskModel in $taskActiveModels) {
            $taskModelSource = Join-Path $taskRoot "resources/models/$taskModel"
            $taskModelTarget = Join-Path $taskTarget "resources/models/$taskModel"
            if (-not (Test-Path -LiteralPath $taskModelSource)) {
                Write-Warning "Optional active model missing, skipping: $taskModel"
                continue
            }
            New-Item -ItemType Directory -Force $taskModelTarget | Out-Null
            # Explicit runtime/document allowlist: never copy download chunks or private evaluation media.
            Get-ChildItem -LiteralPath $taskModelSource -File | Where-Object {
                $_.Name -in @('config.json','model.bin','model_quantized.onnx','bandit-spectral.onnx','window.f32','model-manifest.json','tokenizer.json','vocabulary.txt','vocabulary.json','preprocessor_config.json','source.json','README.md','LICENSE','LICENSE.txt')
            } | Copy-Item -Destination $taskModelTarget -Force
            $taskModelLicenses = Join-Path $taskModelSource 'licenses'
            if (Test-Path -LiteralPath $taskModelLicenses) {
                Copy-Item -LiteralPath $taskModelLicenses -Destination $taskModelTarget -Recurse -Force
            }
        }
    }
    if ($IncludeCuda) {
        foreach ($taskCudaComponent in @('cublas','cuda_runtime','cudnn')) {
            $taskCudaSource = Join-Path $taskRoot "resources/cuda/nvidia/$taskCudaComponent/bin"
            $taskCudaTarget = Join-Path $taskTarget "resources/cuda/nvidia/$taskCudaComponent/bin"
            if (-not (Test-Path -LiteralPath $taskCudaSource)) {
                if ($taskCudaComponent -eq 'cudnn') { continue }
                throw "Missing CUDA component: $taskCudaComponent"
            }
            New-Item -ItemType Directory -Force $taskCudaTarget | Out-Null
            Get-ChildItem -LiteralPath $taskCudaSource -Filter '*.dll' -File | Copy-Item -Destination $taskCudaTarget -Force
        }
        Get-ChildItem (Join-Path $taskRoot 'resources/cuda') -Directory -Filter '*.dist-info' | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination $taskLicenses -Recurse -Force
        }
    }
    $taskLlamaSource = Join-Path $taskRoot 'resources/llama'
    if (Test-Path -LiteralPath $taskLlamaSource) {
        $taskLlamaTarget = Join-Path $taskTarget 'resources/llama'
        New-Item -ItemType Directory -Force $taskLlamaTarget | Out-Null
        Get-ChildItem -LiteralPath $taskLlamaSource -File | Where-Object {
            $_.Name -eq 'llama-server.exe' -or $_.Extension -eq '.dll' -or $_.Name -like 'LICENSE*'
        } | Copy-Item -Destination $taskLlamaTarget -Force
    }
    $taskTranslatorsSource = Join-Path $taskRoot 'resources/models/translators'
    if ($IncludeModels -and (Test-Path -LiteralPath $taskTranslatorsSource)) {
        $taskTranslatorsTarget = Join-Path $taskTarget 'resources/models/translators'
        New-Item -ItemType Directory -Force $taskTranslatorsTarget | Out-Null
        Get-ChildItem -LiteralPath $taskTranslatorsSource -Filter '*.gguf' -File | Copy-Item -Destination $taskTranslatorsTarget -Force
    }
    & (Join-Path $taskMedia 'ffmpeg.exe') -version > (Join-Path $taskTarget 'ffmpeg-build.txt') 2>&1
    Write-Output "Portable package: $taskTarget"
} finally {
    Pop-Location
}
