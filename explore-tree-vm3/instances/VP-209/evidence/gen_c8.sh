#!/usr/bin/env bash
# VP-209: build a batch=4 input set for c8 (n=384,m=768) WITHOUT the slow CPU sim.
# gen_inputs is VP-206's byte-exact copy of the harness Lcg+MakeMatrix (fp64 -> f32).
# Each batch uses its own seed (harness equivalent: continuous RNG stream; documented deviation).
set -euo pipefail
D=/tmp/vm3-VP-209-cand
OUT="$D/d_c8"
mkdir -p "$OUT"
: > "$OUT/A.f32"
: > "$OUT/B.f32"
for b in 0 1 2 3; do
  seed=$((20261021 + b))
  mkdir -p "$D/gen_c8_b$b"
  "/tmp/vm3-VP-206-dump/gen_inputs" --m=768 --n=384 --k=4 --cond=100 --seed=$seed --out="$D/gen_c8_b$b" >/dev/null
  cat "$D/gen_c8_b$b/A_regen.f32" >> "$OUT/A.f32"
  cat "$D/gen_c8_b$b/B_regen.f32" >> "$OUT/B.f32"
done
ls -l "$OUT/A.f32" "$OUT/B.f32"
echo "expected A bytes: $((4*768*384*4))  B bytes: $((4*768*4*4))"
