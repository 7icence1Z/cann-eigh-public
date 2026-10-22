#!/usr/bin/env bash
# 把本实例的双字变体从 /tmp 提升为 gate 可解析的提交候选（仅主控/人工执行，实例本身不调用提交接口）。
#   --variant 名 = W33-V605-b2-tau2f  →  lstsq/work/W33-V605-b2-tau2f/code
set -euo pipefail
SRC=/tmp/vm3-VP-605-tau2f/code
DST=/home/wzh/go/cannjudge/lstsq/work/W33-V605-b2-tau2f
if [ ! -d "$SRC/op_kernel" ]; then echo "[error] 变体源不存在：$SRC（可从 evidence/variant-code/ 恢复 kernel）"; exit 2; fi
mkdir -p "$DST"
cp -a "$SRC"/. "$DST"/
md5sum "$DST/op_kernel/linalg_lstsq.cpp"
echo "[promote] 已就位：$DST/code 等价目录 $DST"
echo "[next] (主控唯一写者) bash /home/wzh/go/cannjudge/lstsq/tools/submit_gate_lstsq.sh --variant W33-V605-b2-tau2f"
