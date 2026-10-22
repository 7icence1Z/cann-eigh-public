#!/usr/bin/env bash
# VP-206 extra: c11-like shape n*k=800 (contest c11 has n*k=800, time analysis says m~n).
set -uo pipefail
D=/tmp/vm3-VP-206-dump
run() {
  local m="$1" n="$2" k="$3" cond="$4" tag="$5"
  local dir="$D/d_$tag"
  mkdir -p "$dir"
  if [ -f /home/wzh/go/verimode3/STOP ]; then echo "STOP present: skip $tag"; return 0; fi
  echo "===== $tag: m=$m n=$n k=$k cond=$cond (n*k=$((n*k))) ====="
  bash "$D/run_dump.sh" --m="$m" --n="$n" --k="$k" --batch=1 --cores=1 --cond="$cond" --dump="$dir" > "$dir/sim.log" 2>&1
  grep -E "^\[(cfg|result|summary)\]" "$dir/sim.log" || true
  "$D/replica" --dir="$dir" --m="$m" --n="$n" --k="$k" > "$dir/replica.log" 2>&1
  grep -E "J1\]|J2\]|J3\]" "$dir/replica.log"
  grep -A 9 "top-8 rel errors" "$dir/replica.log"
}
run 200 200 4 100  n200_m200
run 200 200 4 1e6  n200_m200_cond1e6
echo "C11LIKE DONE"
