#!/usr/bin/env bash
# VP-206: copy per-shape raw logs into evidence/raw with unique names.
set -uo pipefail
EV=/home/wzh/go/verimode3/instances/VP-206/evidence/raw
mkdir -p "$EV"
for d in /tmp/vm3-VP-206-dump/d_*; do
  [ -d "$d" ] || continue
  tag=$(basename "$d")
  [ -f "$d/sim.log" ] && cp "$d/sim.log" "$EV/${tag}_sim.log"
  [ -f "$d/replica.log" ] && cp "$d/replica.log" "$EV/${tag}_replica.log"
done
ls -l "$EV" | tail -20
du -sh "$EV"
