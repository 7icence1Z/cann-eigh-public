#!/bin/bash
# L-07 workspace 毒化实验：同一二进制，只改 workspace 预填内容，位级对拍 solution/residuals
set -uo pipefail
BUILD=/tmp/vm3-L-07/buildP
OUT=/tmp/vm3-L-07/poison_dump
rm -rf "$OUT"; mkdir -p "$OUT"
cd /tmp/vm3-L-07/poison || exit 2
LSTSQ_CPU_SIM_OUT=$BUILD bash local/cpu_sim/build_and_run_lstsq.sh --build-only 2>&1 | tail -3
set +u
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
set -u
A=${ASCEND_HOME_PATH:-/home/wzh/go/ascend/cann-9.0.0}
RP="$A/tools/tikicpulib/lib64/Ascend910B1:$A/tools/tikicpulib/lib64:$A/lib64:$A/tools/simulator/Ascend910B1/lib"
export LD_LIBRARY_PATH="$RP:${LD_LIBRARY_PATH:-}"
cd "$BUILD" || exit 2
echo "binary: $(sha256sum app_cpu | cut -c1-16)"
echo "kernel_md5: $(md5sum /tmp/vm3-L-07/poison/submit/code/op_kernel/linalg_lstsq.cpp | cut -d' ' -f1)"
echo "harness_md5(patched): $(md5sum /tmp/vm3-L-07/poison/local/cpu_sim/cpu_sim_main.cpp | cut -d' ' -f1)"

run() {  # run <tag> <m> <poison-bits>
  local tag=$1 mm=$2 bits=$3
  echo "=== $tag : m=$mm n=16 k=4 ws_poison=$bits ==="
  ./app_cpu --m=$mm --n=16 --k=4 --batch=1 --cores=1 --seed=20261017 --retries=1 \
            --ws-poison=$bits --dump=$OUT/$tag.txt 2>&1 | grep -v "TmSim\|LOG_WARNING"
}

run m33_zero  33 0
run m33_nan   33 0x7fc00000
run m33_1e30  33 0x7149f2ca     # 1e30f
run m32_nan   32 0x7fc00000

echo
echo "=== 位级对拍（cmp；rc=0 表示逐字节相同）==="
for pair in "m33_zero m33_nan" "m33_zero m33_1e30" "m32_nan m33_zero"; do
  set -- $pair
  if cmp -s "$OUT/$1.txt" "$OUT/$2.txt"; then echo "cmp $1 vs $2 : IDENTICAL"; else echo "cmp $1 vs $2 : DIFF"; diff <(head -5 "$OUT/$1.txt") <(head -5 "$OUT/$2.txt") || true; fi
done
echo
echo "=== 各 dump 的 sha256 与前 4 行 ==="
for f in "$OUT"/*.txt; do echo "--- $f  sha256=$(sha256sum "$f" | cut -c1-16)  lines=$(wc -l < "$f")"; head -4 "$f"; done
