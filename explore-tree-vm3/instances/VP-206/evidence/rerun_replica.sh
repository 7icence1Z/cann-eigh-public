#!/usr/bin/env bash
# VP-206: rebuild replica and re-run it over all existing dumps.
set -uo pipefail
D=/tmp/vm3-VP-206-dump
bash "$D/build_replica.sh" || exit 1
run() {
  local tag="$1" m="$2" n="$3"
  echo "=== $tag (m=$m n=$n k=4) ==="
  "$D/replica" --dir="$D/d_$tag" --m="$m" --n="$n" --k=4 > "$D/d_$tag/replica.log" 2>&1
  grep -E "J1|J2|J3" "$D/d_$tag/replica.log"
}
run n64_m128 128 64
run n64_m72 72 64
run n128_m256 256 128
run n128_m136 136 128
