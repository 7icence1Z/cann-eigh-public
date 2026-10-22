# L-09 notes · dtype 与 tiling key 一致性

- 假设：平台下发 bf16 而 kernel 按 float 解释，导致长度/对齐错乱 ⇒ 507035。
- 取证：`bash instances/L-09/evidence/scripts/collect.sh` 生成 01~06 原始输出；`python3 instances/L-09/evidence/scripts/check_dtype_guard.py`（exit=1）生成 07。
- 入口坑：任务书给的 `probe/_probe_6ad33a6a193e507d8ea10577.json` **没有 files/host_cpp 字段**（只有 submission_id/variant/ts/source/problem_id/log），`d.get('status')` 也是 None；改从 `source=/home/wzh/go/cannjudge/lstsq/work/v11-sync/code` 取证，并用 md5 证明它与 `submit/code` 同一份源码（eb40d9bb…）。
- 关键证据 1：`submit/code/op_host/linalg_lstsq.cpp:74/78/82/86` 四处 `.DataType({ge::DT_FLOAT})`，无 DT_BF16；`tiling_key_linalg_lstsq.h` DECL/SEL 均为 `C_DT_FLOAT` 单值（官方骨架是 BF16+FLOAT 双值）。
- 关键证据 2：CANN `template_argument.h:291-320` 的 `FastEncodeTilingKeyDirect` 对 DTYPE 参数不做值域校验（直接 `key |= encodeVal<<bits`），`C_DT_FLOAT=0` / `C_DT_BF16=27` ⇒ bf16 只会算出 key=27，而编译产物只有 key=0，属加载期无匹配，不是"按 float 解释"。
- 关键证据 3：507035 = `ACL_ERROR_RT_VECTOR_CORE_EXCEPTION`，历史日志形态为 `aclrtSynchronizeStreamWithTimeout ... ret=507035` ⇒ kernel 已执行，dtype 合法性问题会在更早的 aclnn 参数校验被拒。
- 结论：FAIL（假设不成立）；防御断言当前 MISSING，补丁提案（host GRAPH_FAILED + 三者自洽校验、kernel `static_assert(sizeof(DT_A)==sizeof(float))`）见 `evidence/08_defensive_guard_proposal.md`，未改 submit/code。
- 状态：未提交平台；STOP 检查 3 次均不存在；只写 `instances/L-09/`。
