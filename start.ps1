# Installs the runtime on first launch, then opens the app without a console window.
param([string]$Clip)
$ErrorActionPreference = 'Stop'
# Short path on purpose: PyTorch fails to load from very long Windows paths.
$venv = Join-Path $env:USERPROFILE '.moreframes\venv'
$stamp = Join-Path $venv 'installed.txt'
$req = Join-Path $PSScriptRoot 'requirements.txt'
$want = (Get-FileHash $req).Hash

foreach ($tool in @(@('uv', 'astral-sh.uv'), @('ffprobe', 'Gyan.FFmpeg'))) {
    if (-not (Get-Command $tool[0] -ErrorAction SilentlyContinue)) {
        Write-Host "$($tool[0]) is missing. Install it with:  winget install $($tool[1])"
        exit 1
    }
}
if (-not (Test-Path $stamp) -or (Get-Content $stamp) -ne $want) {
    Write-Host 'First launch: downloading the libraries (about 3 GB). After this the app opens right away.'
    if (-not (Test-Path "$venv\Scripts\python.exe")) { uv venv --python 3.12 $venv; if ($LASTEXITCODE) { exit 1 } }
    # Every file must match its checksum in requirements.txt, whichever server it comes from.
    uv pip install --python $venv --index-strategy unsafe-best-match --require-hashes --only-binary nvidia-vfx -r $req
    if ($LASTEXITCODE) { exit 1 }
    Set-Content $stamp $want
}
$argList = @("`"$PSScriptRoot\app.py`"")
if ($Clip) { $argList += "`"$Clip`"" }
Start-Process "$venv\Scripts\pythonw.exe" -ArgumentList $argList -WorkingDirectory $PSScriptRoot
