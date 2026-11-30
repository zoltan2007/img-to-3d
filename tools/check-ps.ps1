# Checks start.ps1 and fetch.ps1 with the real PowerShell parser (run on Windows before renting a pod):
#   powershell -NoProfile -ExecutionPolicy Bypass -File .\img-to-3d\tools\check-ps.ps1
# Prints OK, or every parse error with line and column. Also checks the UTF-8 BOM and CRLF line endings.
# This file is ASCII only on purpose (no BOM needed). Exit code 1 on any problem.
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
$bad = 0
foreach ($name in @('start.ps1', 'fetch.ps1', 'tools\check-ps.ps1')) {
    $path = Join-Path $root $name
    if (-not (Test-Path $path)) { Write-Host "MISSING $name"; $bad++; continue }
    $bytes = [IO.File]::ReadAllBytes($path)
    if ($name -ne 'tools\check-ps.ps1') {
        if ($bytes.Length -lt 3 -or $bytes[0] -ne 0xEF -or $bytes[1] -ne 0xBB -or $bytes[2] -ne 0xBF) {
            Write-Host "$name : no UTF-8 BOM (Chinese text breaks in PowerShell 5.1 without it)"; $bad++
        }
    }
    $lf = 0; $crlf = 0
    for ($i = 0; $i -lt $bytes.Length; $i++) {
        if ($bytes[$i] -eq 10) { if ($i -gt 0 -and $bytes[$i - 1] -eq 13) { $crlf++ } else { $lf++ } }
    }
    if ($lf -gt 0) { Write-Host "$name : $lf line(s) end with LF only (expected CRLF)"; $bad++ }
    $tokens = $null
    $errors = $null
    [void][System.Management.Automation.Language.Parser]::ParseFile($path, [ref]$tokens, [ref]$errors)
    foreach ($e in $errors) {
        Write-Host ("{0} : line {1}, column {2}: {3}" -f $name, $e.Extent.StartLineNumber, $e.Extent.StartColumnNumber, $e.Message)
        $bad++
    }
    if (-not $errors) { Write-Host "$name : parsed ($($tokens.Count) tokens, $crlf lines)" }
}
if ($bad) { Write-Host "PROBLEMS: $bad"; exit 1 }
Write-Host "OK"
