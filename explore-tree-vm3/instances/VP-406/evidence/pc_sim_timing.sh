#!/usr/bin/env bash
# VP-406 辅助：CPU 仿真下 V240 与 R4 的 wall_ms 重复测量（3 次，取中位数）。
# 注意：这是 tikicpulib 功能仿真，只反映指令数/搬运次数量级，不作为 J3 真机证据。
set -u
cd /tmp/vm3-VP-406-run || exit 1
for rep in 1 2 3; do
  for v in V240base V406; do
    out=$(bash /home/wzh/go/verimode3/instances/VP-406/evidence/run_sim.sh "/tmp/vm3-VP-406-run/out_$v" \
          --m=32 --n=16 --k=4 --batch=4 --cores=4 --quiet 2>&1 | grep -o "wall_ms=[0-9.]*")
    echo "rep=$rep variant=$v $out"
  done
done
