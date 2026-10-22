# J4 + J5 — 「整批覆盖」机制的准确表述、排查建议与死因卡

> 供 VP-613（n256tile）/ VP-614（n200tile）直接复用。只写**可判定的事实**；平台侧实现未见于本地源码的地方一律标注「未见证据」。

## J4-1 「整批覆盖」——能说到什么程度

**可判定的事实（一手/可复现）**

1. 该错误串**不是平台任务详情 JSON 的字段**。一手记录：Desktop `01-核心资产/eigh工程/CHANGELOG.md:281`
   「平台返回字段**仅** `{testcase_id, time, precision_ratio, testcase_status, score, type, best_time}` —— 无 log/stdout/msg」。
2. 该错误串来自**客户端提交 pipeline 的一个 Python 异常**，抛出点在 `pipeline_submission.py:268`：
   ```
   FileNotFoundError: '<path>/0'
   ```
   出现场合：`6ad19efdaad397b6d9ebe2e6`（n≤256 纯 GM，`Running` ~190 s 后）、`6ad30a35193e507d8e4e7fd2`（safe200，331 s）、
   `6ad6bdb6193e507d8e832c5a`（N200GM2，412 s）、`6ad6c739193e507d8e87c6a1`（N200OPT，453 s）。
3. **因果实验（关键）**：同一个 n≤256 kernel，只要把 `n>128` 改成快速 `return`（`safe128`，`6ad30845193e507d8e4b9d80`），
   同一提交立刻拿到 **6/12 Pass + 逐 case 明细**（整批 181 s）；把守卫放开到 n≤200（`safe200`），立即退回 12/12 Fail（331 s）。
   ⇒ 「整批 Fail」与「n>128 的 case 真正执行」强相关，与「n>128 的 case 是否存在」无关。
4. 4 次 Fail 的整批 wall time 单调跟随 n>128 的工作量：190 s（n=256 首发）→ 331 s（safe200）→ 412 s（N200GM2）→ 453 s（N200OPT）。

**不能断言的部分（未见本地证据，禁止猜测）**

- `pipeline_submission.py` **不在本地任何目录**（`find ~/go/cannjudge -name pipeline_submission.py` 无结果），
  因此「平台是串行等待全部 case 后统一 raise」还是「任一 case 缺 prof 即整体中止」**无从判定**；
  本卡只使用「一次提交的 12 个 case 同时呈现同一条客户端异常」这一**观测**，不描述平台内部实现。
- 「`<path>/0` 是第 0 个 case 的产物路径」是**推测**，未验证；不得据此认定是 tc0。

**建议的准确表述（可直接引用）**

> 当提交中含 `n>128` 且真正执行的 case 时，该次提交在客户端 pipeline 的产物读取阶段抛
> `pipeline_submission.py:268 FileNotFoundError: '<path>/0'`，12 个 case 全部以该错误结束、没有任何 per-case 的
> `precision_ratio`/`time` 落账；把 `n>128` 改为快速 return 后同一提交即恢复 6/12 Pass 与完整 per-case 明细。
> 整批 wall time 随 `n>128` 工作量单调上升（190→331→412→453 s）。平台侧的传播机制本地无源码证据。

## J4-2 三条排查建议（按优先级，均可执行且不依赖平台内部细节）

1. **先消掉已知越界，再测墙**（本实例新增、最高优先）
   下一次 n>128 变体必须带 `ZBT = P + n * n`（槽单位）修复（`evidence/linalg_eigh_zbtfix.cpp` 仅改 L3085 一行）。
   理由：N200OPT 现有版本在 n>128 时越界写 1.84 MB/核（J2-C1 / J3-canary 实证），会把「内核缺陷」与「时间墙」两个变量搅在一起；
   修复后 canary 0 命中且数值逐位不变（`J3-zbtfix-check-seed5.log`）。
2. **做一次「只跑 n=200 单 case」的真机测时**（用 batch=1 的形状，或把守卫改成只放行 n≤200 且 batch==1）
   目的：拿到 n=200 的**真实 per-case wall time**。判据：若 > 180 s ⇒ 时间墙成立（与 N200GM 412 s 一致）；若 < 30 s 仍 Fail ⇒ 才支持「内核崩溃」。
   现有数据只能推出「n=200 两个 case 合计 231 s（412−181）」，即 ~115 s/case，还差一个直接测量。
3. **在提交侧把「哪个 case 缺 prof」落盘**：在 `pipeline_submission.py:268` 抛错处打印 `os.listdir(<path>)` 与实际路径，
   只需一次提交即可把「整批覆盖」从观测升级为定位（是 tc5/tc11 这类 n=200 case，还是别的 case）。
   这一步不需要平台权限，纯客户端改动。

## J5 死因卡（一页版）

```
结论等级：部分证实 + 部分否证（整体 INCONCLUSIVE，缺 per-case 真机数据）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
【假设原样】12/12 Fail 由「某 case 未产出 profiler/输出文件」触发整批覆盖；
            根因是内核在大 n 崩溃（UB 越界/非法访问），不是平台时间墙。

【否证的部分】
✗ UB 越界：N200OPT n=200 实际 UB 占用 59,328 B、safe200 7,424 B，上限 188,416 B
  ⇒ UB 侧无越界（evidence/layout-audit.json 的 ub.total_bytes / USABLE）。
✗ 「不是时间墙」：n>128 工作量的整批 wall = 190/331/412/453 s 单调上升；
  N200GM（无任何越界分支）同样 12/12 Fail ⇒ 时间墙对 N200GM 是充分解释。

【证实的部分】
✓ N200OPT 存在**确证的 GM 越界**（n>128 触发）：
  ZBT 单位不一致（L3085 用 float 单位的 QB+n*n，消费者 L2524/L2540 按槽单位 ×2）
  ⇒ n=200 写越界 1,932,416 B/核（n=129 起即触发）。
  仿真实证：精确切片 + 3MB canary，dirty=318,870 B，起点 1,612,416 B
  = 静态预测 2*ZBT*4 − wsBytes，逐字节吻合（J3-canary-n200-seed5.log）。
  一行修复（ZBT = P + n*n）后 dirty=0 且 pr_V 由 1.0 不变（J3-zbtfix-n200-seed5.log）。
✓ 「整批覆盖」的触发条件已由对照实验确定：n>128 的 case 真跑 ⇒ 12/12 同一条
  pipeline_submission.py:268 FileNotFoundError；n>128 快速 return ⇒ 6/12 Pass + 明细。

【仍未知（不要再猜）】
? 平台把单 case 失败传播为整批覆盖的实现（pipeline_submission.py 不在本地）。
? n=200 的真机 per-case wall time（只有 231 s/2 case 的差值推断，无直接测量）。
? N200GM 412 s 里有多少是等待/多少是算力（无 per-case time 字段）。

【对 VP-613 / VP-614 的直接要求】
1. 任何 n>128 变体必须带 ZBT=P+n*n 修复（否则越界会污染结论）。
2. 提交前跑 canary harness：`evidence/sim_canary_main.cpp` + `linalg_eigh_zbtfix.cpp`
   的用法（把 kernel 换成自己的变体，改 -DEIGH_KERNEL_PATH）：
   ```bash
   source ~/go/ascend/cann/set_env.sh; A=$ASCEND_HOME_PATH; OUT=/tmp/dstedc_sim_build_VP617
   g++ -std=c++17 -I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
     -I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
     -I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils \
     -Isubmit/code/op_kernel -DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 \
     -D_GLIBCXX_USE_CXX11_ABI=0 -DC_DT_FLOAT=0 -DC_DT_BF16=27 \
     -DEIGH_KERNEL_PATH="<你的变体 kernel 绝对路径>" -g -O2 -c work/dstedc/sim/instantiate.cpp -o $OUT/k_mine.o
   g++ <LIBDIRS> -Wl,-rpath,<RP> $OUT/m_canary.o $OUT/k_mine.o -o $OUT/app_mine <LIBS>
   $OUT/app_mine <n> <batch> <uplo> <seed> /tmp/out.txt   # 看 [canary] dirty_bytes=0
   ```
   （LIBDIRS/RP/LIBS 见 `work/dstedc/sim/run.sh:20-24`，逐字照抄即可。）
3. UB 预算别再按「Q 留 UB」估：n>128 时 Q 移 GM，真实 UB 只有 ~59 KB，剩余预算可用于行块/列块缓冲；
   但 tBkt（6,800 floats）与 tSmall（4,960 floats）当前是**零余量**，加列块必须先扩 InitBuffer。
4. safe200 的 GM 段布局是**零余量**（P 242,504 槽 vs 243.. 上限 242,528；gmQ 结尾 = SliceFloats），
   改 safe200 侧任何段尺寸前先调 `EighGmTfSlots`。
```

## 判定（J1–J5）

| 判据 | 结果 | 依据 |
|---|---|---|
| J1 | **INCONCLUSIVE** | 3 个 sid 全部定位并核对结果（其中 `6ad30845` 实为 6/12 Pass），但**本地无任何一次提交的原始响应**（平台 JSON 无 msg 字段、eigh 非 git 仓库、trial-ledger 无 eigh 记录），逐字比对无对象 |
| J2 | PASS | 8 项候选点表（行号 + 触发条件），UB / InitBuffer / GM 三类全覆盖 |
| J3 | PASS | n=200 未降级跑通；无 NaN；canary 实证越界 + 修复验证 |
| J4 | PASS | 机制表述（区分事实与未见证据）+ 3 条可执行建议 |
| J5 | PASS | 本卡 |
