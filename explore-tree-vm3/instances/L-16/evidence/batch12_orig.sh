#!/bin/bash
# L-16: 12 档回归对照（原 kernel，未加零列修法），用于证明修法零回归
set -uo pipefail
APP=/tmp/vm3-L-16/build-orig/app_cpu
RUNNER=/tmp/vm3-L-16/run_case.sh
OUT=/tmp/vm3-L-16/logs-orig
mkdir -p "$OUT"

CASES=(
"G1 32 16 4 1 100 20261017"
"G2b 128 64 4 1 100 20261018"
"G2a 192 96 4 1 100 20261019"
"G3b 512 256 4 1 100 20261020"
"G3a 768 384 4 1 100 20261021"
"B_square 64 64 4 1 100 20261022"
"B_n1 64 1 4 1 10 20261023"
"B_k1 96 48 1 1 100 20261024"
"B_batch3 64 32 4 3 100 20261025"
"B_k64 128 64 64 1 100 20261026"
"B_cond1e3 128 64 4 1 1000 20261027"
"B_m1n1 1 1 1 1 1 20261028"
)

run_one() {
  local name=$1 m=$2 n=$3 k=$4 b=$5 cond=$6 seed=$7
  bash "$RUNNER" "$APP" "/tmp/vm3-L-16/run-orig-12/$name" \
    --m=$m --n=$n --k=$k --batch=$b --cond=$cond --seed=$seed --retries=1 \
    > "$OUT/$name.log" 2>&1
  echo "$name rc=$?" >> "$OUT/rc.txt"
}

i=0
for c in "${CASES[@]}"; do
  set -- $c
  run_one "$@" &
  i=$((i+1))
  if [ $((i % 3)) -eq 0 ]; then wait; fi
done
wait
echo "=== orig 12 档 ==="
for c in "${CASES[@]}"; do
  set -- $c
  printf "%-10s " "$1"
  grep -h "\[summary\]" "$OUT/$1.log" | tail -1
done
