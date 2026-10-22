#!/usr/bin/env bash
# VP-205 J4/J5 对照批量：V78 与 V70 在 batch=1 两档形状 + c11 代理形状(n*k=800,batch=3)
set -uo pipefail
cd /home/wzh/go/verimode3
EV=instances/VP-205/evidence
V78=/home/wzh/go/cannjudge/lstsq/work/W17-V78-reorth/code
V70=/home/wzh/go/cannjudge/lstsq/work/W16-V70-normV/code

run() { # run <code> <label> <log-basename> args...
  local code="$1" label="$2" log="$EV/$(basename "$3")"; shift 3
  echo "=== $log : $* ==="
  bash tools/build_variant.sh "$code" "$label" "$@" > "$log" 2>&1
  echo "  rc=$?"
  grep -E "^\[result\]" "$log" | tail -1
}

# J4 形状 1: 128x64
run "$V78" VP-205-v78a "$EV/sim_b1_n64.log" --m=128 --n=64 --k=4 --batch=1 --cores=1
run "$V70" VP-205-v70a "$EV/sim_b1_n64_v70.log" --m=128 --n=64 --k=4 --batch=1 --cores=1
# J4 形状 2: 256x128
run "$V78" VP-205-v78b "$EV/sim_b1_n128.log" --m=256 --n=128 --k=4 --batch=1 --cores=1
run "$V70" VP-205-v70b "$EV/sim_b1_n128_v70.log" --m=256 --n=128 --k=4 --batch=1 --cores=1
# J5 c11 代理：n*k=800, batch=3, m≈n => 200x200x4x3
run "$V78" VP-205-v78c "$EV/sim_c11.log" --m=200 --n=200 --k=4 --batch=3 --cores=1
run "$V70" VP-205-v70c "$EV/sim_c11_v70.log" --m=200 --n=200 --k=4 --batch=3 --cores=1
echo "=== ALL DONE ==="
