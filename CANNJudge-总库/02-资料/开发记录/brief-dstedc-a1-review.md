# 本轮 DSTEDC kernel 化三模型审查 brief

> 阶段标记：本地 P0b 目标卡已由用户确认；将先做一个小而可验证的 P1 增量，随后 P2 三模型审查。

## 目标与范围
当前 CANNJudge `eigh` 基线 M1DSTEQR-3b（4/12 Pass）。唯一首要目标是 12 个检定点全部通过；性能优化冻结。用户明确批准扩展到 GM workspace/分块，以覆盖 n=128、n=512 和 batch case。禁止将任何合法测试规模通过保护 return 静默跳过。平台提交需单独确认，不属于本轮授权。

## P0a 基准调查摘要（本机实测与实现契约）
- Python 原型：`work/dstedc/dstedc_lapack.py`，n=26..512 已打通，two-float 48-bit 符号实测无反号于关键小中规模；实际残差记录见 `dynamic-task-brief-current.md` 与 eigh CHANGELOG。
- 当前 kernel：`submit/code/op_kernel/linalg_eigh.cpp` 的 M1D3 n≤24 已平台 4/12；n>24 仍为 Jacobi；workspace 形参未用。
- Ascend C 限制：设备侧没有 double，也不能递归；GM workspace 需通过 host tiling 预留且 kernel 参数为用户 workspace 基址。
- 内存侧约束：N≤64 可先 UB 路线，但这不是最终目标边界；全 12 点必须继续做 GM workspace/分块覆盖。

## 路线事实
golden 已确认为 `numpy.linalg.eigh = dsyevd`；n≤25 走 `dsteqr`，n≥26 走 `dstedc`。Python 原型 `work/dstedc/dstedc_lapack.py` 已完成到 n=512 的逻辑链；关键修复是叶子 D 与 Z 列同步升序排序、`dlaed4 MAXIT=300`。当前 ASC kernel 的 M1D n≤24 路径已通过并必须原样保留。kernel 现有 `workspace` 形参尚未消费，host `currentWorkspace[0]=0`。

## 目标卡验收契约（用户已拍板）
- 交付目标：12/12 testcase 全 Pass；tc0/3/6/9 的 M1D3 路径不可退步。
- 覆盖边界：n=15/16/25/50/64/100/128/200/512 和实际 batch；所有合法 testcase，不得以 UB return 跳过。
- 资源方案：允许引入 GM workspace/分块，host/kernel scratch 布局须一致、每核/每 batch 访问不重叠。
- 纪律：性能冻结；每一版源码变更前完整备份 kernel/host/tiling 三文件；每次只做一个可判读变量；未获用户再次确认不得平台提交。
- 本轮阶段：只做 Dlamrg 单函数实现与 CPU 独立 harness 验证，不改变数值路径、不动提交源、不提交平台。

## P1 本轮变更快照（仅 review scope）

单变量预期：只加入可复用的 `Dlamrg` helper，不连接 DSTEDC 调用点，检验 LAPACK 两路径所需排序索引的方向、1-based 与稳定性语义。验收：覆盖 `(1,1)/(1,-1)`、四方向组合、空段、相等值及 two-float case，并通过 ASC syntax check。
当前 kernel 增加了未接入调用路径的 helper `Dlamrg`：方向参数必须为 ±1；输出保留 LAPACK 1-based index 到 `LocalTensor<int32_t>`；输入 `valueStride=1` 比普通 float，`valueStride=2` 按 `[hi,lo]` 字典序比 two-float。经 review 增补 lo tie-break，且方向相反时以相反 lo 顺序维持每段单调方向。改动前快照为 `versions/vDlamrg-probe-20261012/`；two-float 调整前另有 `versions/vDlamrg-tfcompare-20261012/`；最后 tie-order 修订前有 `versions/vDlamrg-directionfix-20261012/`。host/tiling 哈希保持不变。最终 helper 独立 harness 9 case 通过，ASC syntax check 通过。平台提交源与 bot/src 未同步，也未提交平台。

## P2 三模型审查裁决记录
- 初轮独立 review 找到 two-float hi-only 比较风险；已改为 `[hi,lo]` 词典序，方向相反时按该段 monotone 方向比较 lo，完全相同按第一段优先。相关初轮 review 子任务无法访问写者仓库路径的证据，因此以主会话实际实现及测试为准，不采纳其未验证的 UB 与 AoS 假设。
- Dlamrg 仍未接入数值路径，当前审查只覆盖 helper 逻辑，无法证明 DSTEDC 端到端正确或 12/12 有提升。
- 风险/待办：ASC host syntax check 可通过，但 `LocalTensor<int32_t>` 的设备端行为没有真实 910B 验证；下一步应在编译/仿真调用链里接入一个最小 dlamrg 纯单测，然后再移植 dlaed5/6/4。1-based index 在消费点要显式转 0-based。

## 约束
本轮平台提交未执行；因 Dlamrg helper 尚未进入算法路径，没有覆盖提交源，且用户未授权本轮平台提交。