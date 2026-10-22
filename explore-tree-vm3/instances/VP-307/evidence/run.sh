#!/usr/bin/env bash
# VP-307 reproduce: per-step error curve of the last RHS column.
# Requires the VP-206 CPU-sim dumps (A.f32 / B.f32 / sol.f32) under /tmp/vm3-VP-206-dump.
set -euo pipefail
W=${W:-/tmp/vm3-VP-307-work}
D=${D:-/tmp/vm3-VP-206-dump}
SRC=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$W"
cp "$SRC/dump_curve.cpp" "$W/dump_curve.cpp"
cd "$W"
g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math dump_curve.cpp -o dump_curve

./dump_curve --dir="$D/d_n64_m128"          --m=128 --n=64  --k=4 --out=c64.json  --txt=c64.txt
./dump_curve --dir="$D/d_n128_m256"         --m=256 --n=128 --k=4 --out=c128.json --txt=c128.txt
./dump_curve --dir="$D/d_n64_m128_cond1e6"  --m=128 --n=64  --k=4 --out=c64c.json --txt=c64c.txt

cp "$SRC/summarize.py" "$SRC/j3.py" .
python3 summarize.py
python3 j3.py

echo "--- head-line checks ---"
grep -E "^\[(fidelity|ref|jump|final)\]" c64.txt c128.txt c64c.txt
