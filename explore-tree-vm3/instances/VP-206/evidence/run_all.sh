#!/usr/bin/env bash
# VP-206: run all four (n,k=4) shapes through CPU sim (dump) + local f32 replica.
set -uo pipefail
D=/tmp/vm3-VP-206-dump
run_one() {
  local m="$1" n="$2" k="$3" tag="$4"
  local dir="$D/d_$tag"
  mkdir -p "$dir"
  if [ -f /home/wzh/go/verimode3/STOP ]; then echo "STOP present: skip $tag"; return 0; fi
  echo "===== $tag: m=$m n=$n k=$k ====="
  bash "$D/run_dump.sh" --m="$m" --n="$n" --k="$k" --batch=1 --cores=1 --dump="$dir" > "$dir/sim.log" 2>&1
  local rc=$?
  grep -E "^\[(cfg|result|summary)\]" "$dir/sim.log" || true
  if [ $rc -ne 0 ]; then echo "[warn] sim rc=$rc for $tag"; fi
  "$D/replica" --dir="$dir" --m="$m" --n="$n" --k="$k" > "$dir/replica.log" 2>&1
  tail -n 20 "$dir/replica.log"
}
run_one 128 64 4 n64_m128
run_one 72  64 4 n64_m72
run_one 256 128 4 n128_m256
run_one 136 128 4 n128_m136
echo "ALL DONE"
