<#
.SYNOPSIS
  Agent-neutral CANNLab loop: upload one package, run it remotely, run a local
  command in parallel, download result.tar.gz, and run local result analysis.

.DESCRIPTION
  This script talks to a normal Chrome DevTools Protocol port. It does not use
  Codex APIs or browser state owned by an agent. Start the dedicated CANNLab
  Chrome with the repository launcher so port 9222 is available.

  The remote machine runs one candidate at a time. The local command is started
  while the remote job is running, which leaves the CPU/hostsim side available
  for preparing the next candidate.
#>
[CmdletBinding()]
param(
    [ValidateSet('upload-run','resume','download','help')]
    [string]$Action = 'help',
    [string]$Package,
    [string]$RemoteRoot = '/mnt/workspace/w38-ubcol256-clean',
    [string]$TargetId,
    [string]$ControlTargetId,
    [string]$LocalCommand,
    [string]$ResultPath,
    [string]$OssHash = 'oss-daf0db3081fcfed4685fca5a25e45200a831d8a9',
    [int]$PollSeconds = 5,
    [int]$ChunkChars = 6000,
    [switch]$StopAfter
)

$ErrorActionPreference = 'Stop'
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Cdp = Join-Path $Here 'cdp.js'
$StateDir = Join-Path $Here 'state'
New-Item -ItemType Directory -Force $StateDir | Out-Null

function Die([string]$Message) { throw $Message }

function Invoke-Cdp([string[]]$CdpArgs) {
    $out = & node $Cdp @CdpArgs 2>&1
    if ($LASTEXITCODE -ne 0) { Die (($out -join "`n")) }
    return $out
}

function Get-Targets {
    $out = Invoke-Cdp @('targets')
    $line = $out | Where-Object { $_ -like 'TARGETS=*' } | Select-Object -Last 1
    if (-not $line) { Die 'CDP 没有返回 targets；确认专用 CANNLab Chrome 的 9222 端口已开启。' }
    return ($line.Substring(8) | ConvertFrom-Json)
}

function Resolve-Target([string]$Wanted, [switch]$WebIde, [switch]$Control) {
    $targets = Get-Targets
    if ($Wanted) {
        $t = $targets | Where-Object { $_.id -eq $Wanted -or $_.webSocketDebuggerUrl -eq $Wanted } | Select-Object -First 1
    } elseif ($WebIde) {
        $t = $targets | Where-Object { $_.url -like '*dev.gitcode.com/devdesktop/webide*' } | Select-Object -First 1
    } elseif ($Control) {
        $t = $targets | Where-Object { $_.url -like '*gitcode.com/org/cann/cannlab/environment*' } | Select-Object -First 1
    }
    if (-not $t -or -not $t.webSocketDebuggerUrl) { Die '找不到目标页面；请确认 WebIDE/控制台页面已打开，并使用 CANNLab 专用 Chrome。' }
    return $t.webSocketDebuggerUrl
}

function Send-Terminal([string]$Ws, [string]$Command) {
    for ($try = 1; $try -le 3; $try++) {
        try {
            Invoke-Cdp @('type','--target',$Ws,'--text',$Command) | Out-Host
            return
        } catch {
            if ($try -eq 3) { throw }
            Invoke-Cdp @('new-terminal','--target',$Ws) | Out-Host
            Start-Sleep -Seconds 3
        }
    }
}

function Read-RemoteText([string]$Ws, [string]$Path) {
    $out = Invoke-Cdp @('read','--target',$Ws,'--path',$Path,'--oss-hash',$OssHash)
    $line = $out | Where-Object { $_ -like 'TEXT_JSON=*' } | Select-Object -Last 1
    if (-not $line) { return $null }
    $obj = $line.Substring(10) | ConvertFrom-Json
    if ($obj.error -or [int]$obj.status -ge 400) { return $null }
    return [string]$obj.body
}

function Download-Remote([string]$Ws, [string]$RemotePath, [string]$LocalPath) {
    $out = Invoke-Cdp @('download','--target',$Ws,'--path',$RemotePath,'--oss-hash',$OssHash)
    $line = $out | Where-Object { $_ -like 'BINARY_JSON=*' } | Select-Object -Last 1
    if (-not $line) { Die "下载失败：$RemotePath" }
    $obj = $line.Substring(13) | ConvertFrom-Json
    if ($obj.error -or [int]$obj.status -ge 400) { Die "远端文件读取失败：$RemotePath $($obj.error)" }
    [IO.File]::WriteAllBytes($LocalPath, [Convert]::FromBase64String([string]$obj.base64))
    Write-Host "[download] $RemotePath -> $LocalPath ($($obj.bytes) bytes)"
}

function Upload-Package([string]$Ws, [string]$TarPath) {
    if (-not (Test-Path -LiteralPath $TarPath)) { Die "找不到上传包：$TarPath" }
    $remoteTar = "$RemoteRoot/upload.tar.gz"
    Send-Terminal $Ws "mkdir -p '$RemoteRoot' && rm -f '$remoteTar' '$RemoteRoot/upload.ok'"
    $b64 = [Convert]::ToBase64String([IO.File]::ReadAllBytes((Resolve-Path -LiteralPath $TarPath)))
    for ($i = 0; $i -lt $b64.Length; $i += $ChunkChars) {
        $n = [Math]::Min($ChunkChars, $b64.Length - $i)
        $chunk = $b64.Substring($i, $n)
        Send-Terminal $Ws "printf '%s' '$chunk' | base64 -d >> '$remoteTar'"
        Write-Progress -Activity '上传 CANNLab 包' -Status "$i / $($b64.Length)" -PercentComplete ([int](100 * $i / $b64.Length))
    }
    Write-Progress -Activity '上传 CANNLab 包' -Completed
    Send-Terminal $Ws "cd '$RemoteRoot' && tar -tzf upload.tar.gz >/dev/null && tar xzf upload.tar.gz && echo UPLOAD_OK > upload.ok"
    for ($i = 0; $i -lt 24; $i++) {
        if (Read-RemoteText $Ws "$RemoteRoot/upload.ok") { Write-Host '[upload] UPLOAD_OK'; return }
        Start-Sleep -Seconds 2
    }
    Die '远端没有出现 upload.ok；上传或解包失败。'
}

