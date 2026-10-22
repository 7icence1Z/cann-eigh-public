#!/usr/bin/env bash
set -u
OUT="/home/wzh/go/verimode3/instances/VP-04/evidence/resource-monitor.txt"
{
  echo "command: bash /home/wzh/go/verimode3/instances/VP-04/evidence/monitor.sh"
  echo "started_utc: $(date -u +%FT%TZ)"
  echo "host: $(uname -a)"
  echo "meminfo_initial:"
  grep -E '^(MemTotal|MemAvailable|SwapTotal|SwapFree):' /proc/meminfo
  echo "vmstat_oom_initial: $(grep '^oom_kill ' /proc/vmstat)"
  echo "samples: second reasonix_processes reasonix_rss_kb memavailable_kb swapused_kb oom_kill"
  for i in $(seq 1 60); do
    psout=$(ps -eo pid=,comm=,rss=)
    read -r count rss < <(printf '%s\n' "$psout" | awk '$2=="reasonix" {n++;s+=$3} END {print n+0,s+0}')
    read -r avail swapfree < <(awk '/^MemAvailable:/ {a=$2} /^SwapFree:/ {s=$2} END {print a,s}' /proc/meminfo)
    oom=$(grep '^oom_kill ' /proc/vmstat | awk '{print $2}')
    printf '%s %s %s %s %s %s\n' "$i" "$count" "$rss" "$avail" "$(( $(awk '/^SwapTotal:/ {print $2}' /proc/meminfo) - swapfree ))" "$oom"
    sleep 1
  done
  echo "dmesg_oom_matches:"
  dmesg 2>&1 | grep -iE 'oom-kill|out of memory|killed process' | tail -n 20 || true
  echo "finished_utc: $(date -u +%FT%TZ)"
} > "$OUT" 2>&1
cat "$OUT"
