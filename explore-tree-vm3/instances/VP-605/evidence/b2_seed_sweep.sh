#!/usr/bin/env bash
# VP-605 / B2：基线 vs 双字变体的 seed 扫描（同一 shape 下比 margin / worst_rel）
#   两个 app_cpu 都来自 tools/build_variant.sh 的产物目录，直接复用，不重复编译。
# 用法：bash b2_seed_sweep.sh            # 默认 shape B (64x64x8) 与 A (64x16x1)，seed 1..4
set -uo pipefail
source /home/wzh/go/ascend/cann/set_env.sh 2>/dev/null || true
BASE=/tmp/vm3-VP-605base-build
VAR=/tmp/vm3-VP-605t2f-build
SEEDS="${SEEDS:-1 2 3 4}"
OUT=/tmp/vm3-VP-605-tau2f/sweep
mkdir -p "$OUT"

run_one() { # $1=bin dir  $2=tag  $3=shape args...
    local dir="$1" tag="$2"; shift 2
    ( cd "$dir" && ./app_cpu "$@" 2>&1 | grep -E "^\[result\]|^\[summary\]" | sed "s/^/[$tag]/" )
}

printf '%-6s %-10s %-16s %-12s %-8s %-14s %-8s\n' tag shape seed sol_worst_rel margin res_worst_rel
for shape in "A:--m=64 --n=16 --k=1" "B:--m=64 --n=64 --k=8"; do
    tag="${shape%%:*}"; args="${shape#*:}"
    for s in $SEEDS; do
        for pair in "base:$BASE" "var:$VAR"; do
            t="${pair%%:*}"; d="${pair#*:}"
            line=$(run_one "$d" "$t" $args --batch=1 --cores=1 --seed="$s" --retries=1)
            echo "$line" >> "$OUT/sweep_${tag}_${t}.log"
            printf '%-6s %-10s %-16s %s\n' "$t" "$tag" "seed=$s" "$(echo "$line" | tr '\n' ' ')"
        done
    done
done
echo "[sweep done] 原始输出在 $OUT"
