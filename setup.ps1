[CmdletBinding()]
param([switch]$Neural,[switch]$Mcp,[switch]$Capture,[switch]$Verify)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
function Run-Checked {
    param([string]$Exe,[string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Exe exited with code $LASTEXITCODE" }
}
if (-not (Test-Path '.venv\Scripts\python.exe')) {
    if (Get-Command py -ErrorAction SilentlyContinue) { Run-Checked py @('-3','-m','venv','.venv') }
    elseif (Get-Command python -ErrorAction SilentlyContinue) { Run-Checked python @('-m','venv','.venv') }
    else { throw 'Install a supported 64-bit Python first (3.11 or 3.12 recommended).' }
}
$Python = (Resolve-Path '.venv\Scripts\python.exe').Path
Run-Checked $Python @('-m','pip','install','-r','requirements.txt')
if ($Neural) { Run-Checked $Python @('-m','pip','install','--index-url','https://download.pytorch.org/whl/cpu','torch') }
if ($Mcp) { Run-Checked $Python @('-m','pip','install','-r','requirements-mcp.txt') }
if ($Capture) { Run-Checked $Python @('-m','pip','install','-r','requirements-capture.txt') }
if ($Verify) {
    if ($Neural) { Run-Checked $Python @('verify_no_training.py') }
    else { Run-Checked $Python @('verify_no_training.py','--base-only') }
}
Write-Host 'NativeEar dependencies installed. No pretrained model weights fetched. No capture or CapCut modification performed.'
