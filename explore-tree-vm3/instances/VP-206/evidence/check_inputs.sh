#!/usr/bin/env bash
# VP-206: prove the dumped inputs are reproducible from the fixed seed.
set -uo pipefail
D=/tmp/vm3-VP-206-dump
g++ -std=c++17 -O2 -ffp-contract=off -o "$D/gen_inputs" "$D/gen_inputs.cpp" || exit 1
chk() {
  local tag="$1" m="$2" n="$3" k="$4" cond="$5"
  local dir="$D/d_$tag"
  echo "=== $tag m=$m n=$n k=$k cond=$cond ==="
  "$D/gen_inputs" --m="$m" --n="$n" --k="$k" --cond="$cond" --seed=20261017 --out="$dir"
  echo -n "A dump  : "; sha256sum "$dir/A.f32" | cut -d' ' -f1
  echo -n "A regen : "; sha256sum "$dir/A_regen.f32" | cut -d' ' -f1
  echo -n "B dump  : "; sha256sum "$dir/B.f32" | cut -d' ' -f1
  echo -n "B regen : "; sha256sum "$dir/B_regen.f32" | cut -d' ' -f1
  cmp -s "$dir/A.f32" "$dir/A_regen.f32" && echo "A: byte-identical" || echo "A: MISMATCH"
  cmp -s "$dir/B.f32" "$dir/B_regen.f32" && echo "B: byte-identical" || echo "B: MISMATCH"
}
chk n64_m128 128 64 4 100
chk n64_m72 72 64 4 100
chk n128_m256 256 128 4 100
chk n128_m136 136 128 4 100
chk n64_m128_cond1e6 128 64 4 1e6
chk n128_m256_cond1e6 256 128 4 1e6
chk n200_m200 200 200 4 100
chk n200_m200_cond1e6 200 200 4 1e6
