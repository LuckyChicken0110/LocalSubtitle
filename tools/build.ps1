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
    & $taskPython tools/collect_licenses.py $taskLicenses
    & (Join-Path $taskMedia 'ffmpeg.exe') -version > (Join-Path $taskTarget 'ffmpeg-build.txt') 2>&1
    Write-Output "Portable package: $taskTarget"
} finally {
    Pop-Location
}
