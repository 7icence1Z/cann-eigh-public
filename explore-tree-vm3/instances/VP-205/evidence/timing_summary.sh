#!/usr/bin/env bash
# VP-205 汇总：抽 attempt=1 的 wall_ms / sol_worst_rel / bad_sol，算相对 V70 的倍数
set -uo pipefail
cd /home/wzh/go/verimode3/instances/VP-205/evidence
echo "shape | variant | wall_ms | sol_worst_rel | bad_sol | bad_res | verdict"
for pair in "b4:sim_b4.log:sim_b4_v70.log:32x16x4_b4c4" \
            "n64:sim_b1_n64.log:sim_b1_n64_v70.log:128x64x4_b1" \
            "n128:sim_b1_n128.log:sim_b1_n128_v70.log:256x128x4_b1" \
            "c11:sim_c11.log:sim_c11_v70.log:200x200x4_b3"; do
  IFS=: read -r tag vlog blog shape <<< "$pair"
  for v in V78 V70; do
    f=$vlog; [ "$v" = V70 ] && f=$blog
    line=$(grep -m1 "^\[result\] attempt=1 " "$f")
    printf '%s | %s | %s\n' "$shape" "$v" "$(echo "$line" | sed 's/^\[result\] //')"
  done
done
echo
echo "=== attempt=1 时间倍数(V78/V70) ==="
for pair in "b4:sim_b4.log:sim_b4_v70.log:32x16x4_b4c4" \
            "n64:sim_b1_n64.log:sim_b1_n64_v70.log:128x64x4_b1" \
            "n128:sim_b1_n128.log:sim_b1_n128_v70.log:256x128x4_b1" \
            "c11:sim_c11.log:sim_c11_v70.log:200x200x4_b3"; do
  IFS=: read -r tag vlog blog shape <<< "$pair"
  a=$(grep -m1 "^\[result\] attempt=1 " "$vlog" | sed -n 's/.*wall_ms=\([0-9.]*\).*/\1/p')
  b=$(grep -m1 "^\[result\] attempt=1 " "$blog" | sed -n 's/.*wall_ms=\([0-9.]*\).*/\1/p')
  awk -v s="$shape" -v a="$a" -v b="$b" 'BEGIN{printf "%s: V78=%s V70=%s ratio=%.2fx\n", s, a, b, a/b}'
done
