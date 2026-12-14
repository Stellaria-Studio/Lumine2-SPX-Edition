# Windows x64, fresh directory. Requires uv and PowerShell 7.
[CmdletBinding()]
param([Parameter(Mandatory=$true)][string]$SdkZip)
$ErrorActionPreference = 'Stop'
function Invoke-UvCommand {
    & uv @args
    if ($LASTEXITCODE) { throw "uv failed with exit $LASTEXITCODE" }
}
$archive = (Resolve-Path -LiteralPath $SdkZip).Path
if ((Get-FileHash -Algorithm SHA256 -LiteralPath $archive).Hash -ne 'd7102c33c4c84f9c678eb273ba4da926a79ed66377289208727d991e48fbdf8f') {
    throw 'Expected BasicX-SDK-0B01-dev5.zip'
}
Push-Location -LiteralPath $PSScriptRoot
try {
    $sdk = 'upstream/BasicX-SDK-0B01-dev5/files'
    $nx = 'results/dev5-gpu/nightly103'
    if ((Test-Path host) -or (Test-Path "$nx/env") -or (Test-Path $sdk)) {
        throw 'Use a fresh extraction. No existing SDK or venv will be replaced.'
    }
    Expand-Archive -LiteralPath $archive -DestinationPath $sdk
    Invoke-UvCommand venv --no-project --python 3.13 host
    Invoke-UvCommand pip install --python host/Scripts/python.exe numpy==2.4.6 opencv-python-headless==4.10.0.84 psutil==7.2.2
    Invoke-UvCommand venv --no-project --python 3.13 "$nx/env"
    $py = "$nx/env/Scripts/python.exe"
    Invoke-UvCommand pip install --python $py --link-mode copy --no-deps --prerelease allow --index https://nightly.repo.amd.com/rocm/whl-next/ -r requirements-amd.txt
    Invoke-UvCommand pip install --python $py --link-mode copy --no-deps -r requirements-base.txt 'rocm-bootstrap==0.3.0'
    Invoke-UvCommand pip check --python $py
    & $py -I -B -X utf8 init_rocm.py
    if ($LASTEXITCODE) { throw 'ROCm init failed' }
} finally {
    Pop-Location
}
