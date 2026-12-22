param([string]$Archive)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$interactive = !$Archive
if ($interactive) {
    Add-Type -AssemblyName System.Windows.Forms
    $dialog = New-Object Windows.Forms.OpenFileDialog
    $dialog.Filter = "Lumine 2 SPX Edition 0B02|*.zip"
    if ($dialog.ShowDialog() -ne 'OK') { exit 0 }
    $Archive = $dialog.FileName
}
$zip = [IO.Compression.ZipFile]::OpenRead($Archive)
$sha = [Security.Cryptography.SHA256]::Create()
function Matches($file,$expected) {
    if (![IO.File]::Exists($file)) { return $false }
    $stream = [IO.File]::OpenRead($file)
    try {
        if ($stream.Length -ne $expected.bytes) { return $false }
        return [BitConverter]::ToString($sha.ComputeHash($stream)).Replace('-','') -eq $expected.sha256
    } finally { $stream.Dispose() }
}
try {
    $checks = [IO.File]::ReadAllText((Join-Path $PSScriptRoot 'recovery.json')) | ConvertFrom-Json
    $count = 0
    foreach ($item in $checks.PSObject.Properties) {
        $name = $item.Name
        $path = $PSScriptRoot
        foreach ($part in $name.Split('/')) {
            if (!$part -or $part -in '.', '..' -or $part -match '[:\\]') { throw 'Invalid component path' }
            $path = Join-Path $path $part
            if ((Test-Path -LiteralPath $path) -and (([IO.File]::GetAttributes($path) -band [IO.FileAttributes]::ReparsePoint) -ne 0)) { throw 'Linked destination' }
        }
        if (Matches $path $item.Value) { continue }
        $entry = $zip.GetEntry("Lumine 2 SPX Edition/$name")
        if (!$entry -or $entry.Length -ne $item.Value.bytes) { throw "Missing or mismatched component $name" }
        [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($path))
        $temp = $path + '.' + [guid]::NewGuid().ToString('N')
        try {
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,$temp)
            if (!(Matches $temp $item.Value)) { throw "Incorrect checksum for $name" }
            if ([IO.File]::Exists($path)) { [IO.File]::Replace($temp,$path,$temp+'.old'); [IO.File]::Delete($temp+'.old') }
            else { [IO.File]::Move($temp,$path) }
            $count++
        } finally { [IO.File]::Delete($temp) }
    }
    if ($interactive) { [void][Windows.Forms.MessageBox]::Show("Verified. Repaired $count files. Restart Lumine 2.") }
} finally { $zip.Dispose(); $sha.Dispose() }
