#!/usr/bin/env bash
# L-09 证据采集：dtype 与 tiling key 一致性
# 复现：bash instances/L-09/evidence/scripts/collect.sh
set -u
OUT="$(cd "$(dirname "$0")/.." && pwd)"
LSTSQ=/home/wzh/go/cannjudge/lstsq
CANN=/home/wzh/go/ascend/cann-9.0.0/x86_64-linux
PROBE=$LSTSQ/probe/_probe_6ad33a6a193e507d8ea10577.json

{
  echo "# 01 probe json 实测"
  echo "## file: $PROBE"
  echo "\$ cat <probe json>"
  cat "$PROBE"
  echo
  echo "\$ grep -c '\"files\"' <probe json>"
  grep -c '"files"' "$PROBE"
  echo "## 顶层键"
  head -1 "$PROBE" | tr ',' '\n' | grep -o '"[a-z_]*":'
  echo "## 结论: 无 files/host_cpp 字段；DT_FLOAT 需经 probe.source 指向的代码取证。"
} > "$OUT/01_probe_json.txt" 2>&1

{
  echo "# 02 op_host DT_FLOAT 声明（probe.source 指向 v11-sync）"
  echo "\$ grep -n 'DT_' $LSTSQ/work/v11-sync/code/op_host/linalg_lstsq.cpp"
  grep -n "DT_" "$LSTSQ/work/v11-sync/code/op_host/linalg_lstsq.cpp"
  echo
  echo "\$ grep -n 'DT_' $LSTSQ/submit/code/op_host/linalg_lstsq.cpp"
  grep -n "DT_" "$LSTSQ/submit/code/op_host/linalg_lstsq.cpp"
  echo
  echo "## md5 对比（probe 提交源码 vs 当前 submit/code）"
  md5sum "$LSTSQ/work/v11-sync/code/op_host/linalg_lstsq.cpp" \
         "$LSTSQ/submit/code/op_host/linalg_lstsq.cpp"
  echo
  echo "## 声明段 submit/code/op_host/linalg_lstsq.cpp:72-90"
  sed -n '72,90p' "$LSTSQ/submit/code/op_host/linalg_lstsq.cpp" | cat -n
  echo
  echo "## 结论: Input A/B + Output solution/residuals 共 4 处 ge::DT_FLOAT，无 DT_BF16。"
} > "$OUT/02_op_host_dtype_decl.txt" 2>&1

{
  echo "# 03 tiling key：提交版 vs 官方骨架"
  echo "\$ cat -n $LSTSQ/submit/code/op_kernel/tiling_key_linalg_lstsq.h"
  cat -n "$LSTSQ/submit/code/op_kernel/tiling_key_linalg_lstsq.h"
  echo
  echo "\$ cat -n $LSTSQ/official-skeleton/op_kernel/tiling_key_linalg_lstsq.h"
  cat -n "$LSTSQ/official-skeleton/op_kernel/tiling_key_linalg_lstsq.h"
  echo
  echo "## 官方骨架 op_host 的 dtype 声明（证明模板原本允许 BF16）"
  grep -n "DataType" "$LSTSQ/official-skeleton/op_host/linalg_lstsq.cpp"
  echo
  echo "## 结论: 官方模板 DT_A={C_DT_BF16, C_DT_FLOAT} 双实例；提交版收窄为 {C_DT_FLOAT} 单实例。"
} > "$OUT/03_tiling_key_vs_official.txt" 2>&1

{
  echo "# 04 tiling key 编码机制（CANN 9.0.0 头文件实证）"
  echo "## \$ grep -n 'C_DT_FLOAT\|C_DT_BF16' $CANN/include/graph/c_types.h"
  grep -n "C_DT_FLOAT\|C_DT_BF16" "$CANN/include/graph/c_types.h"
  echo
  echo "## ASCENDC_TPL_SEL_PARAM / FastEncodeTilingKeyDirect"
  sed -n '286,332p' "$CANN/asc/include/utils/tiling/template_argument.h" | cat -n
  echo
  echo "## 关键: DTYPE 参数分支不做值域校验（仅 ASCENDC_TPL_UINT 校验并返回 INVALID_TILING_KEY）"
  echo "## 因此运行期 bf16(DT=27) 会直接编码出 key=27，而编译期只存在 key=0(FLOAT) 实例。"
} > "$OUT/04_key_encode_mechanism.txt" 2>&1

{
  echo "# 05 507035 语义 + 真机日志上下文"
  echo "\$ grep -n -B2 -A2 507035 $CANN/include/acl/error_codes/rt_error_codes.h"
  grep -n -B2 -A2 "507035" "$CANN/include/acl/error_codes/rt_error_codes.h"
  echo
  echo "## 平台历史真机日志（/tmp/cann-data-*）中的 507035 上下文"
  grep -rho "aclrtSynchronizeStreamWithTimeout(stream, 3000) failed , ret=507035" /tmp/cann-data-* 2>/dev/null | sort | uniq -c
  echo
  echo "## 结论: 507035 = ACL_ERROR_RT_VECTOR_CORE_EXCEPTION（向量核异常），"
  echo "##       发生在 aclrtSynchronizeStream 同步点 => kernel 已下发并执行，dtype 校验已通过。"
} > "$OUT/05_507035_semantics.txt" 2>&1

{
  echo "# 06 提交版 kernel 的 dtype 使用面（模板 DT_A vs 全 float 计算）"
  echo "\$ grep -n 'template\|__gm__ DT_A\|LocalTensor<float>\|sizeof(float)' $LSTSQ/submit/code/op_kernel/linalg_lstsq.cpp | head -40"
  grep -n "template\|__gm__ DT_A\|LocalTensor<float>\|sizeof(float)" "$LSTSQ/submit/code/op_kernel/linalg_lstsq.cpp" | head -40
  echo
  echo "## 核函数入口（无 dtype 运行期参数）"
  sed -n '25,48p;320,335p' "$LSTSQ/submit/code/op_kernel/linalg_lstsq.cpp" | cat -n
} > "$OUT/06_kernel_dtype_usage.txt" 2>&1

echo "collect.sh done -> $OUT"
ls -l "$OUT"
