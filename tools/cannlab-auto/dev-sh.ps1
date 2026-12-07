<#
.SYNOPSIS
  Run one bash script in the CANNLab WebIDE terminal and return its output.

.DESCRIPTION
  The script body is shipped as base64 in short chunks and decoded remotely, so
  the terminal only ever receives simple `echo -n '<b64>' >> file` commands.
  Long payloads containing quotes/braces/pipes previously left bash stuck in a
  continuation prompt and swallowed all later input.

  Scratch files live under /mnt/workspace/_dsh_tmp because the WebIDE resource
  API cannot serve /tmp (reads there always return 404).

.EXAMPLE
  powershell -NoProfile -File dev-sh.ps1 -Cmd "ls /mnt/workspace" -TimeOut 30

.EXAMPLE
  powershell -NoProfile -File dev-sh.ps1 -CmdFile C:\tmp\cmd.txt -TimeOut 240
#>
param(
    [string]$Cmd,
    [string]$CmdFile,
    [int]$TimeOut = 120,
    [int]$PollMs = 2000,
    [int]$Chunk = 4000,
    [switch]$Bare
)

$ErrorActionPreference = 'Stop'

if ($CmdFile) {
    $Cmd = Get-Content -LiteralPath $CmdFile -Raw
}
if (-not $Cmd) { throw 'need -Cmd or -CmdFile' }
$Cmd = $Cmd -replace "`r`n", "`n"

$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Cdp = Join-Path $Here 'cdp.js'
$Hash = 'oss-daf0db3081fcfed4685fca5a25e45200a831d8a9'

function Cdp([string[]]$CdpArgs) {
    $out = & node $Cdp @CdpArgs 2>&1
    if ($LASTEXITCODE -ne 0) { throw (($out -join "`n")) }
    return $out
}
function Focus-Terminal([string]$Ws) {
    # A real mouse click is required: the xterm focus JS alone is not enough once the
    # IDE panel loses OS focus, and then Input.dispatchKeyEvent Enter never arrives
    # (regression: every typed line concatenated into one unterminated command).
    $expr = "(() => { const t=document.querySelector('.terminal-wrapper.active .xterm')||document.querySelector('.xterm'); if(!t) return 'none'; const r=t.getBoundingClientRect(); if(r.width<50) return 'none'; return Math.round(r.left+r.width/2)+','+Math.round(r.top+r.height/2); })()"
    $raw = & node (Join-Path $Here 'cdpraw.js') --target $Ws --expr $expr 2>&1 | Select-Object -Last 1
    if ($raw -notlike 'EVAL=*') { return }
    $val = $raw.Substring(5).Trim('"')
    if ($val -eq 'none' -or $val -eq '') { return }
    $xy = $val.Split(',')
    & node (Join-Path $Here 'click.js') --target $Ws --x $xy[0] --y $xy[1] 2>&1 | Out-Null
    Start-Sleep -Milliseconds 250
}
function Send([string]$Ws, [string]$Text) {
    # pastekey.js 先显式聚焦 xterm 的 helper textarea 再 insertText，并自带回车。
    # 必须这样做：页面重载后 cdp.js type 的 Input.insertText 会被 xterm.js 忽略
    # （表现为只有回车生效、文字打不进去），这是 2026-11-05 卡住一小时的根因。
    # IME may consume the first Enter as a text commit; these commands are noninteractive.
    $confirm = & node (Join-Path $Here 'pastekey.js') --target $Ws --text $Text --enter 2 2>&1
    if ($LASTEXITCODE -ne 0) { throw ($confirm -join "`n") }
    Start-Sleep -Milliseconds 200
}
function Read-Remote([string]$Ws, [string]$Path) {
    $line = Cdp @('read', '--target', $Ws, '--path', $Path, '--oss-hash', $Hash) |
        Where-Object { $_ -like 'TEXT_JSON=*' } | Select-Object -Last 1
    if (-not $line) { return $null }
    return ($line.Substring(10) | ConvertFrom-Json)
}

$targetsLine = Cdp @('targets') | Where-Object { $_ -like 'TARGETS=*' } | Select-Object -Last 1
if (-not $targetsLine) { throw 'CDP returned no targets' }
$targets = $targetsLine.Substring(8) | ConvertFrom-Json
$ws = ($targets | Where-Object { $_.url -like '*dev.gitcode.com/devdesktop/webide*' } | Select-Object -First 1).webSocketDebuggerUrl
if (-not $ws) { throw 'no WebIDE target' }

$tag = [guid]::NewGuid().ToString('N').Substring(0, 10)
$scratch = '/mnt/workspace/_dsh_tmp'
$outFile = "$scratch/dsh_$tag.out"
$rcFile = "$scratch/dsh_$tag.rc"
$b64File = "$scratch/dsh_$tag.b64"
$shFile = "$scratch/dsh_$tag.sh"

$b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($Cmd))

# mkdir, then append the base64 in <=$Chunk char chunks, then decode and run.
# $Chunk 默认 4000；insertText 修复后大块可靠，大脚本上传快得多。
Send $ws "mkdir -p $scratch; rm -f $b64File $rcFile"
$chunks = [math]::Ceiling($b64.Length / $Chunk)
for ($i = 0; $i -lt $chunks; $i++) {
    $len = [Math]::Min($Chunk, $b64.Length - $i * $Chunk)
    $part = $b64.Substring($i * $Chunk, $len)
    Send $ws "echo -n '$part' >> $b64File"
}
Send $ws "base64 -d $b64File > $shFile; bash $shFile > $outFile 2>&1; echo `$? > $rcFile"

$deadline = (Get-Date).AddSeconds($TimeOut)
$rc = $null
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Milliseconds $PollMs
    $obj = Read-Remote $ws $rcFile
    if ($obj -and $obj.status -lt 400 -and "$($obj.body)".Trim() -match '^-?\d+$') {
        $rc = [int]"$($obj.body)".Trim(); break
    }
}

$body = ''
$obj2 = Read-Remote $ws $outFile
if ($obj2 -and $obj2.status -lt 400) { $body = $obj2.body }

if ($Bare) { Write-Output $body } else {
    Write-Output "----- rc=$rc (sh=$shFile) -----"
    Write-Output $body
    Write-Output "------------------"
}
if ($null -eq $rc) { exit 124 }
exit $rc
