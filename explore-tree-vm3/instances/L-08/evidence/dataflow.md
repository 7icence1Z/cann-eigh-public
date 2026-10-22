# L-08 · ubC 复用脏值与 bank 冲突 —— 数据流证伪报告

**结论（一句话）**：假设**不成立**。`ubC` 在 residuals 段进入累加前**有两处显式清零**（L292-293 外层、L295-297 每列内层），
且 QR 段的 `ubC` 每次使用都是「整列 DMA 载入 → 标量读 → 整列写回」，读点不依赖上一段遗留值；
CPU 仿真给出因果链：**保留清零 = PASS（res_worst_rel=1.718e-07）**，**删掉清零 = FAIL（bad_res=4, res_worst_rel=1.038e+01）**。

- 判定口径：PASS = 假设成立（存在跨段污染）。本实例三项判据全部可判定完成，但**污染本体被证伪** ⇒ `verdict = FAIL`。
- 分析对象：`/tmp/vm3-L-08/lstsq/submit/code/op_kernel/linalg_lstsq.cpp`（从 `/home/wzh/go/cannjudge/lstsq/submit` 复制）。

---

## 判据 1：ubC 每段首次写前是否有初始化 —— **有**

分段按源码注释 `// ---------- N)` 自动切分（`check_ubC_dataflow.py`，非硬编码行号）。

| 段 | 说明 | 段内 ubC 首访问 | 初始化 | 依据 |
|---|---|---|---|---|
| S1 `1)` | 转置 A→AT | 无 ubC 读写 | — | 该段只用 ubRow/ubT |
| S2 `2)` | 转置 B→BT | 无 ubC 读写 | — | 该段只用 ubRow/ubT |
| S3 `3)` | Householder QR | **L197 `DataCopyPad(ubC, mWs[colC], cpCol, pad0)`（写）** | ✅ | 整列 DMA 写，长度 `cpCol = colBytes = mMp*4` ⇒ 覆盖下标 `[0, mMp)` ⊇ 后续读集 `[j, mA)` |
| S4 `4)` | 回代 R X = C | 无 ubC 读写 | — | 该段只用 ubX/ubCol/ubSol |
| S5 `5)` | residuals | **L292 `ubC.SetValue(i, 0.0f)`（写）** | ✅ | 清零下界 `i=mN`，与后续读点区间 `[mN, mA)` 同界；另有 L296 每列 c 再清一次 |

关键源码（`evidence/source_snippets.txt`）：

```cpp
// 3a) A 的右侧列（L197 起）            // 3b) B 的全部列（L220 起）
AscendC::DataCopyPad(ubC, mWs[colC], cpCol, pad0);   // ← 整列覆盖 [0,mMp)
...
// 5) residuals（L291 起）
if (mA > mN) {
    for (uint32_t i = mN; i < mA; ++i) {
        ubC.SetValue(i, 0.0f);          // ubC 作累加器     ← L292 外层清零
    }
    for (int32_t c = (int32_t)mK - 1; c >= 0; --c) {
        for (uint32_t i = mN; i < mA; ++i) {
            ubC.SetValue(i, 0.0f);                          // ← L296 每列清零
        }
```

> 注：L292-293 是冗余清零（同一列 c 进入时 L296 会再清），但**冗余 ≠ 缺失**，不影响判据 1 的结论。
> 机器判定：`judge1_pass = true`（`evidence/dataflow_check.json`）。

## 判据 2：所有 i<n 的读点是否依赖上一段值 —— **否**

ubC 全部读访问共 **8 个**（`GetValue` 6 个 + 整列回写 2 个；同一行可既读又写，如 L206/L229/L305，
必须按访问而非按行计数）：

| 读点 | 段 | 下标区间 | 可能 i<n | 依赖上一段 | 理由 |
|---|---|---|---|---|---|
| L202 | S3a | `i∈[j, mA)` | 是 | **否** | 同段同迭代 L197 整列 DMA 写，覆盖 `[0,mMp)` |
| L206 | S3a | `i∈[j, mA)` | 是 | **否** | 同上（RHS 读，先于同行 SET） |
| L210 | S3a | 整列回写 | — | 否 | 不产生标量读，且 L197 已整列覆盖 |
| L225 | S3b | `i∈[j, mA)` | 是 | **否** | 同段 L220 整列 DMA 写，覆盖 `[0,mMp)` |
| L229 | S3b | `i∈[j, mA)` | 是 | **否** | 同上 |
| L233 | S3b | 整列回写 | — | 否 | 同上 |
| **L305** | **S5** | **`i∈[mN, mA)`** | **否（下界=mN=n）** | **否** | 其前 L292/L296 已清零同一区间 |
| **L314** | **S5** | **`i∈[mN, mA)`** | **否（下界=mN=n）** | **否** | 同上；且 residuals 段**从不读 ubC 的 `i<n` 下标** |

两条关键事实：
1. residuals 段（唯一跨段复用点）读 ubC 的下界是 `mN`（=n），**读集与 QR 段遗留的 `i<n` 脏值区间完全不相交**；
2. QR 段里 `i<n` 的读点全部发生在「整列 DMA 载入之后」，读到的是本次从 GM 载入的列值，与上一段/上一迭代无关。

机器判定：`judge2_pass = true`；逐用例 over-approx 检查（12 个 shape）亦全部 `dirty_overlaps_seg5_read_range=False`
（`evidence/dataflow_raw.json` 的 `per_case`）。

## 判据 3：污染不成立，故「修法」= 现状；用仿真给出因果证据

用 CANN `tikicpulib` CPU 功能仿真（真 kernel 源码 + fp64 golden，判据 `1e-4 + 1e-4*|want|`），G1 = (m=32,n=16,k=4,batch=1)：

| 变体 | 相对提交源码的差异 | sol_worst_rel | res_worst_rel | bad_res | 结果 |
|---|---|---|---|---|---|
| **base**（= 提交源码） | 无 | 3.298e-06 | **1.718e-07** | 0 | **PASS** |
| `noclear`（= 假设声称的状态） | 删 L292-293 + L296-297 两处清零 | 3.298e-06 | **1.038e+01** | 4/4 | **FAIL**（4 次重试同值） |
| `dirty1e3` | 删清零 + 进入段 5 前把 ubC 全填 1e3 | 3.298e-06 | 1.071e+07 | 4/4 | **FAIL** |

读法：
- `noclear` 与 `base` 只差两处清零 ⇒ **清零是载荷性的、且当前源码中确实存在**；
- 三个变体的 `sol_worst_rel` 完全相同（3.298e-06）⇒ ubC 复用只可能影响 residuals，**不会**产生 507035 这类运行时异常；
- 若真有污染，症状是数值错误（bad_res），而非 `ACL_ERROR_RT_VECTOR_CORE_EXCEPTION`。

复现：

```bash
S=/tmp/vm3-L-08/lstsq; cp -r /home/wzh/go/cannjudge/lstsq/{submit,local} $S/
python3 /tmp/vm3-L-08/make_variants.py --src $S/submit/code/op_kernel/linalg_lstsq.cpp --outdir /tmp/vm3-L-08/variants
bash /tmp/vm3-L-08/run_variant.sh --label base-G1     --kernel /tmp/vm3-L-08/variants/linalg_lstsq.base.cpp     --m=32 --n=16 --k=4 --batch=1
bash /tmp/vm3-L-08/run_variant.sh --label noclear-G1  --kernel /tmp/vm3-L-08/variants/linalg_lstsq.noclear.cpp  --m=32 --n=16 --k=4 --batch=1
bash /tmp/vm3-L-08/run_variant.sh --label dirty1e3-G1 --kernel /tmp/vm3-L-08/variants/linalg_lstsq.dirty1e3.cpp --m=32 --n=16 --k=4 --batch=1
```

## 附：关于标题里的「bank 冲突」

本假设正文只主张「未清零导致跨段污染」。ubC 是单个 `TBuf tC` 上的单缓冲 LocalTensor，无 ping-pong 别名、
无跨核共享；其访问只有整列 `DataCopyPad` 与 S 管线标量读写。CPU 仿真功能正确（PASS）说明即便存在 bank/对齐类
硬件效应，也**未改变功能结果**，无法解释 507035 异常。此项不构成本假设成立的证据。

## 诚实边界

- 本实例**未上真机、未提交平台**（纪律 1），507035 的复现与否不由本实例判定；本实例只判定「该假设能否解释它」。
- 仿真平台为 `tikicpulib` 功能仿真（`ASCENDC_CPU_DEBUG`），只验证数值语义，不含时序/银行/流水模型。
- `dirty`（1e30 注入）变体在 harness 里显示 PASS 是**盲区假象**：1e30² 溢出为 inf，`tsum_add` 产生 NaN，
  而 harness 的比较 `err > lim` / `err/lim > margin` 对 NaN 恒为 false ⇒ 不计入 bad_res。已改用有限脏值 1e3 复测，
  得到 FAIL（bad_res=4）。1e30 版仅作坑记录，不作为证据。
