#!/usr/bin/env bash
# VP-206 supplementary diagnosis: ill-conditioned data (cond=1e6), same seed.
# Tests whether hard mismatches (beyond the contest tolerance) appear and WHERE.
set -uo pipefail
D=/tmp/vm3-VP-206-dump
run() {
  local m="$1" n="$2" k="$3" cond="$4" tag="$5"
  local dir="$D/d_$tag"
  mkdir -p "$dir"
  if [ -f /home/wzh/go/verimode3/STOP ]; then echo "STOP present: skip $tag"; return 0; fi
  echo "===== $tag: m=$m n=$n k=$k cond=$cond ====="
  bash "$D/run_dump.sh" --m="$m" --n="$n" --k="$k" --batch=1 --cores=1 --cond="$cond" --dump="$dir" > "$dir/sim.log" 2>&1
  grep -E "^\[(cfg|result|summary)\]" "$dir/sim.log" || true
  "$D/replica" --dir="$dir" --m="$m" --n="$n" --k="$k" > "$dir/replica.log" 2>&1
  grep -E "J1\]|J2\]|J3\]" "$dir/replica.log"
  grep -A 9 "top-8 rel errors" "$dir/replica.log"
}
run 128 64 4 1e6 n64_m128_cond1e6
run 256 128 4 1e6 n128_m256_cond1e6
echo "COND DONE"
