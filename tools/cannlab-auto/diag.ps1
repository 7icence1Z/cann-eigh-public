param(
    [Parameter(Mandatory=$true)][string]$Cmd,
    [Parameter(Mandatory=$true)][string]$OutPath,
    [string]$TargetId = 'F32978F41B3A7EF10C199AB880CC1718',
    [int]$WaitSec = 8,
    [string]$OssHash = 'oss-daf0db3081fcfed4685fca5a25e45200a831d8a9'
)
$ErrorActionPreference = 'Stop'
$Here   = Split-Path -Parent $MyInvocation.MyCommand.Path
$Cdp    = Join-Path $Here 'cdp.js'
$DevKey = Join-Path $Here 'dev-key.js'

$raw = & node $Cdp targets 2>&1
$line = $raw | Where-Object { $_ -like 'TARGETS=*' } | Select-Object -Last 1
if (-not $line) { throw 'CDP targets unavailable' }
$targets = $line.Substring(8) | ConvertFrom-Json
$t = $targets | Where-Object { $_.id -eq $TargetId } | Select-Object -First 1
if (-not $t) { throw "target $TargetId not found" }
$ws = $t.webSocketDebuggerUrl
Write-Host ("WS=" + $ws)

Write-Host '--- type ---'
& node $Cdp type --target $ws --text $Cmd
Start-Sleep -Milliseconds 500
Write-Host '--- enter ---'
& node $DevKey --target $ws --enter 2
Start-Sleep -Seconds $WaitSec
Write-Host '--- read ---'
& node $Cdp read --target $ws --path $OutPath --oss-hash $OssHash
