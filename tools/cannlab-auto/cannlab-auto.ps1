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
            $typed = @(Invoke-Cdp @('type','--target',$Ws,'--text',$Command))
            $typed | Out-Host
            if ($typed -match '^FOCUS=no-xterm$') {
                if ($try -eq 3) { Die 'WebIDE 没有可用终端。' }
                Invoke-Cdp @('new-terminal','--target',$Ws) | Out-Host
                Start-Sleep -Seconds 3
                continue
            }
            # Confirm a noninteractive shell command when IME consumed the first Enter.
            $confirm = & node (Join-Path $Here 'dev-key.js') --target $Ws --enter 2 2>&1
            if ($LASTEXITCODE -ne 0) { Die ($confirm -join "`n") }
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
    $obj = $line.Substring(12) | ConvertFrom-Json
    if ($obj.error -or [int]$obj.status -ge 400) { Die "远端文件读取失败：$RemotePath $($obj.error)" }
    [IO.File]::WriteAllBytes($LocalPath, [Convert]::FromBase64String([string]$obj.base64))
    Write-Host "[download] $RemotePath -> $LocalPath ($($obj.bytes) bytes)"
}

function Upload-Package([string]$Ws, [string]$TarPath) {
    if (-not (Test-Path -LiteralPath $TarPath)) { Die "找不到上传包：$TarPath" }
    $remoteTar = "$RemoteRoot/upload.tar.gz"
    # --- 终端预检（2026-11-02 新增）-------------------------------------------------
    # 为什么：base64 分块是逐条 `printf '%s' '...'` 打进终端的。只要有一块的引号没闭合，
    # shell 就停在 `>` 续行提示上，之后每一条命令都被吸进那个未闭合的字符串 —— 全程零报错，
    # upload.ok 永远不出现，而调用方要打完 24 万字符、等满 8 分钟才知道。
    # 实测：连续两次失败（179 KB / 268 KB），症状完全一致，包大小与内容都没问题。
    # 修法：先让终端执行一条命令并回读，确认它是活的再开始打字；失败就立刻退出并给诊断。
    Send-Terminal $Ws "mkdir -p '$RemoteRoot'"
    Send-Terminal $Ws "rm -f '$RemoteRoot/probe.ok' && echo PROBE_OK > '$RemoteRoot/probe.ok'"
    $pd = (Get-Date).AddSeconds(45); $seen = $false
    while ((Get-Date) -lt $pd) {
        if (Read-RemoteText $Ws "$RemoteRoot/probe.ok") { $seen = $true; break }
        Start-Sleep -Seconds 2
    }
    if (-not $seen) {
        Die "终端预检失败：WebIDE 终端无法执行命令（多半停在未闭合引号的续行上）。请先执行 `node cdp.js new-terminal` 换一个新终端再重试。"
    }
    Write-Host '[upload] 终端预检通过'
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
    $localBytes = (Get-Item -LiteralPath $TarPath).Length
    $dl = (Get-Date).AddMinutes(8)
    while ((Get-Date) -lt $dl) {
        if (Read-RemoteText $Ws "$RemoteRoot/upload.ok") { Write-Host '[upload] UPLOAD_OK'; return }
        Start-Sleep -Seconds 2
    }
    if (Read-RemoteText $Ws "$RemoteRoot/upload.ok") { Write-Host '[upload] UPLOAD_OK'; return }
    Die "远端没有出现 upload.ok（本地包 $localBytes B）；上传或解包失败。"
}

function Start-RemoteRun([string]$Ws) {
    $cmd = "cd '$RemoteRoot' && rm -f run.rc run.rc.pending result.tar.gz && mkdir -p logs outputs && (bash remote_run.sh > run.log 2>&1; rc=`$?; echo `$rc > run.rc.pending; tar czf result.tar.gz --transform='s/run[.]rc[.]pending/run.rc/' logs outputs run.log run.rc.pending 2>/dev/null && mv run.rc.pending run.rc) >/dev/null 2>&1 &"
    Send-Terminal $Ws $cmd
    Write-Host '[remote] remote_run.sh started'
}

function Invoke-LocalParallel([string]$Command) {
    if (-not $Command) { return $null }
    $log = Join-Path $StateDir ("local-" + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
    $err = "$log.err"
    $p = Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-Command',$Command) -RedirectStandardOutput $log -RedirectStandardError $err -PassThru
    Write-Host "[local] pid=$($p.Id) log=$log"
    return @{ Process = $p; Log = $log }
}

function Wait-Remote([string]$Ws) {
    for (;;) {
        $rc = Read-RemoteText $Ws "$RemoteRoot/run.rc"
        if ($rc -match '^\s*-?\d+\s*$') { return [int]$rc.Trim() }
        Start-Sleep -Seconds $PollSeconds
    }
}

function Save-State([hashtable]$State) {
    $path = Join-Path $StateDir ($State.tag + '.json')
    $State | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $path -Encoding UTF8
    Write-Host "[state] $path"
}

# ---- 真机互斥锁 -------------------------------------------------------------
# 为什么必须有：cdp.js 的 `type` 只能定位「当前 active 的 xterm」
# （filter 里写的就是 .terminal-wrapper.active）。WebIDE 里「最后创建的终端」
# 就是 active，所以两个 agent 各自 new-terminal 之后，先来的那个的按键会打进
# 后建的终端 —— 纯静默串台：双方都收不到错误，只会拿到别人的日志/被污染的包。
# 2026-11-02 实测：5 个 agent 在 3 分钟内同时上传，我的 99 946 B 包在远端
# 解包失败（tar -tzf 不过），因为 base64 分块被另一路打进别的终端。
#
# 串行化同时是测量纪律：16 vCPU 上并发跑 -j8 构建会让 1~2 us 的时间分辨力失效。
# 交互式会话内用 Local\ 命名互斥体（不需要 SeCreateGlobalPrivilege）。
$script:RealMachineMutex = $null

function Enter-RealMachineLock([int]$TimeoutMinutes = 180) {
    if ($env:CANNLAB_NO_LOCK -eq '1') { Write-Host '[lock] CANNLAB_NO_LOCK=1，跳过加锁'; return }
    $m = New-Object System.Threading.Mutex($false, 'Local\CannlabRealMachine_v1')
    $deadline = (Get-Date).AddMinutes($TimeoutMinutes)
    $announced = $false
    $t0 = Get-Date
    while ((Get-Date) -lt $deadline) {
        $signalled = $false
        try {
            $signalled = $m.WaitOne(15000)
        } catch [System.Threading.AbandonedMutexException] {
            Write-Host '[lock] 前一个持有者异常退出，接管锁'
            $signalled = $true
        }
        if ($signalled) {
            $script:RealMachineMutex = $m
            $waited = [int]((Get-Date) - $t0).TotalSeconds
            Write-Host "[lock] 已获得真机锁（等待 ${waited}s）"
            return
        }
        if (-not $announced) {
            Write-Host '[lock] 真机被其他 agent 占用，排队等待……（勿开第二个进程）'
            $announced = $true
        }
    }
    $m.Dispose()
    Die "等待真机锁超时（${TimeoutMinutes} 分钟）"
}

function Exit-RealMachineLock() {
    if ($script:RealMachineMutex) {
        try { $script:RealMachineMutex.ReleaseMutex() } catch { }
        try { $script:RealMachineMutex.Dispose() } catch { }
        $script:RealMachineMutex = $null
        Write-Host '[lock] 已释放真机锁'
    }
}

if ($Action -eq 'help') {
    Write-Host '最小用法（先用 CANNLab 专用 Chrome 开启 9222，并打开 WebIDE）：'
    Write-Host '  powershell -File tools/cannlab-auto/cannlab-auto.ps1 -Action upload-run ...'
    Write-Host '如果页面已有 WebIDE，脚本会自动找第一个 dev.gitcode.com WebIDE target。'
    Write-Host '只使用独立 Chrome 的 CDP，不依赖 Codex。'
    exit 0
}

$ws = Resolve-Target $TargetId -WebIde
Enter-RealMachineLock
$tag = Split-Path -Leaf ($RemoteRoot.TrimEnd('/'))
$state = @{ tag = $tag; started = (Get-Date).ToString('o'); remoteRoot = $RemoteRoot; package = $Package; status = 'running' }
try {
    if ($Action -eq 'upload-run') {
        Upload-Package $ws $Package
        $local = Invoke-LocalParallel $LocalCommand
        Start-RemoteRun $ws
        $remoteRc = Wait-Remote $ws
        $state.remote_rc = $remoteRc
        if ($remoteRc -eq 0) { $state.status = 'remote_ok' } else { $state.status = 'remote_failed' }
        if ($ResultPath) { $out = $ResultPath } else { $out = Join-Path (Split-Path -Parent $Package) 'result.tar.gz' }
        Download-Remote $ws "$RemoteRoot/result.tar.gz" $out
        $state.result = $out
        if (Test-Path 'D:\cann2026\tools\analyze_result.py') {
            $analysis = @(python 'D:\cann2026\tools\analyze_result.py' $out)
            $analysis | Out-Host
            $state.analysis = ($analysis -join "`n")
        }
        if ($local) { $local.Process.WaitForExit(); $state.local_rc = $local.Process.ExitCode; $state.local_log = $local.Log }
    } elseif ($Action -eq 'resume') {
        $remoteRc = Wait-Remote $ws
        $state.remote_rc = $remoteRc
        if ($remoteRc -eq 0) { $state.status = 'remote_ok' } else { $state.status = 'remote_failed' }
        if ($ResultPath) { $out = $ResultPath } else { $out = Join-Path $StateDir ($tag + '-result.tar.gz') }
        Download-Remote $ws "$RemoteRoot/result.tar.gz" $out
        $state.result = $out
    } elseif ($Action -eq 'download') {
        if ($ResultPath) { $out = $ResultPath } else { $out = Join-Path $StateDir ($tag + '-result.tar.gz') }
        Download-Remote $ws "$RemoteRoot/result.tar.gz" $out
        $state.status = 'downloaded'; $state.result = $out
    } else { Die "未知 Action：$Action" }
} finally {
    Save-State $state
    Exit-RealMachineLock
}
