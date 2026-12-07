# ============================================================================
#  CANNLab dedicated no-proxy browser launcher (auto CDN DNS fix)
# ----------------------------------------------------------------------------
#  Symptom this solves:
#    Chrome resolves cdn-static.gitcode.com to an unreachable CDN edge
#    (observed: 58.205.193.77 / .78 -> TCP 443 dead), so every CANNLab
#    JS/CSS request dies with ERR_CONNECTION_TIMED_OUT and the page stays on an
#    empty Nuxt skeleton. Looks like "the platform is broken".
#
#  Verified facts (2026-10-19):
#    - WSL curl -> 200 ; Windows curl -k -> 200 ; known edge IPs -> 200
#    - --disable-quic and --disable-features=DnsOverHttps do NOT help
#    - --host-resolver-rules="MAP cdn-static.gitcode.com <good-ip>" -> 15 ms OK
#
#  Strategy: candidate pool = cached good IP + built-in known-good IPs + system
#  DNS answers; probe TLS/SNI on 443; pin the first reachable one. The winner is
#  cached, so later launches start fast even when system DNS keeps returning a
#  dead edge.
# ============================================================================

param(
    [switch]$NoProbe,
    [switch]$KeepExisting,
    [switch]$Diagnose
)

$ErrorActionPreference = 'SilentlyContinue'

$Domain     = 'cdn-static.gitcode.com'
$Chrome     = 'C:\Program Files\Google\Chrome\Application\chrome.exe'
$ProfileDir = Join-Path $env:USERPROFILE 'cannlab-chrome'
$StartUrl   = 'https://gitcode.com/?tn=cannlab-environment'
$CacheDir   = Join-Path $env:LOCALAPPDATA 'CANNLab'
$CacheFile  = Join-Path $CacheDir 'cdn-edge-cache.txt'

# Edge IPs verified reachable from this machine (safe fallback when DNS lies).
$KnownGood = @(
    '119.147.111.76',
    '183.60.152.179',
    '14.29.44.94',
    '119.147.112.105',
    '183.61.228.76',
    '183.3.202.29'
)

function Test-Tls([string]$ip, [string]$sni, [int]$timeoutMs = 2500) {
    $tcp = New-Object System.Net.Sockets.TcpClient
    try {
        $ar = $tcp.BeginConnect($ip, 443, $null, $null)
        if (-not ($ar.AsyncWaitHandle.WaitOne($timeoutMs, $false) -and $tcp.Connected)) { return $false }
        $cb = [System.Net.Security.RemoteCertificateValidationCallback] { param($s, $c, $ch, $e) $true }
        $ssl = New-Object System.Net.Security.SslStream($tcp.GetStream(), $false, $cb)
        $ssl.AuthenticateAsClient($sni)
        $ok = $ssl.IsAuthenticated
        $ssl.Close()
        return $ok
    } catch { return $false }
    finally { $tcp.Close() }
}

function Get-Candidates {
    $list = New-Object System.Collections.Generic.List[string]
    if (Test-Path $CacheFile) {
        (Get-Content $CacheFile -ErrorAction SilentlyContinue) | ForEach-Object {
            $v = $_.Trim()
            if ($v) { [void]$list.Add($v) }
        }
    }
    foreach ($ip in $KnownGood) { [void]$list.Add($ip) }
    $dnsIps = Resolve-DnsName -Name $Domain -Type A -ErrorAction SilentlyContinue |
              Where-Object { $_.IPAddress } |
              Select-Object -ExpandProperty IPAddress
    foreach ($ip in $dnsIps) { [void]$list.Add($ip) }
    ,($list | Select-Object -Unique)
}

$candidates = Get-Candidates
$chosen = $null
$report = @()

if (-not $NoProbe) {
    foreach ($ip in $candidates) {
        $ok = Test-Tls $ip $Domain
        $report += ('{0,-16} {1}' -f $ip, $(if ($ok) { 'OK' } else { 'dead' }))
        if ($ok -and -not $chosen) { $chosen = $ip }
    }
}

if ($Diagnose) {
    Write-Host "[CANNLab] TLS probe for $Domain :" -ForegroundColor Cyan
    $report | ForEach-Object { Write-Host "  $_" }
    if ($chosen) { Write-Host "[CANNLab] Would pin: $chosen" -ForegroundColor Green }
    else { Write-Host "[CANNLab] No reachable edge found." -ForegroundColor Red }
    return
}

if ($chosen) {
    if (-not (Test-Path $CacheDir)) { New-Item -ItemType Directory -Path $CacheDir -Force | Out-Null }
    Set-Content -Path $CacheFile -Value $chosen -Encoding ASCII
} else {
    Write-Host "[CANNLab] WARNING: no reachable CDN edge; launching with system DNS." -ForegroundColor Yellow
    Write-Host "[CANNLab] Run with -Diagnose to see the probe table." -ForegroundColor Yellow
}

$argLine = @(
    '--no-proxy-server',
    '--remote-debugging-port=9222',
    '--remote-allow-origins=*',
    ('--user-data-dir="{0}"' -f $ProfileDir)
) -join ' '

if ($chosen) {
    $argLine += (' --host-resolver-rules="MAP {0} {1}"' -f $Domain, $chosen)
    Write-Host "[CANNLab] CDN edge pinned to $chosen" -ForegroundColor Green
}

$argLine += (' "{0}"' -f $StartUrl)

if ($KeepExisting) {
    Write-Host "[CANNLab] Would run: `"$Chrome`" $argLine"
    return
}

Write-Host "[CANNLab] Launching dedicated no-proxy Chrome (separate profile)..." -ForegroundColor Cyan
Start-Process -FilePath $Chrome -ArgumentList $argLine
