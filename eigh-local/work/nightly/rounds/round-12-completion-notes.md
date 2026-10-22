# 第 12 轮完成说明（dsh 执行体 → 主控）

> 红线：只改了 `submit/code/op_kernel/linalg_eigh.cpp` 一个文件；`versions/`、`docs/`、
> `CHANGELOG.md`、测试脚本/资产 **0 改动**；未提交平台。备份在 `work/nightly/rounds/round-12-pre/`。

## 结论一句话

**成功**：按任务书方向实施的「条件触发 MGS + 高精度重归一化」**已生效并被实测证实有效**——
本地 `n=128 batch=16 seed=101` 的失配 **4/16 → 0/16**（464 → 0 个失配元素），
`n=100 batch=16` **1/16 → 0/16**（90 → 0），其余全部形状保持 `pr_V=1.0` 零回退。
关键是：任务书给的两条验收命令（`build.sh` / `test/eigh_local_check.py`）**在仓库中不存在**，
我改用仓库真实的 `submit/check_build.sh` + `work/nightly/verify.py` + `work/dstedc/sim/` 完成验收。

## ① 改了什么（文件 + 行号）

**唯一改动文件**：`submit/code/op_kernel/linalg_eigh.cpp`（纯插入，**0 行删除**）

| 位置 | 内容 |
|---|---|
| **L2398-2490** | 新增 `EighAbsF()` + `PostMGSAndNormalizeCols(LocalTensor<float>& Qout, int64_t n)`：单个 `for(j)` 外层循环内完成「Kahan 列范数 → 条件 MGS 消去(k<j) → Kahan 重算 → 牛顿精化重归一化」 |
| **L2716** | `M1DSolve2(cUb,...)` 之后插入 `PostMGSAndNormalizeCols(Q, n);`（25<n≤50 UB 路径） |
| **L2753** | `M1DSolve2(tGm,...)` 之后插入 `PostMGSAndNormalizeCols(Q, n);`（50<n≤128 GM 路径） |

### 对审核者 3 条 REJECT 意见的逐条处置（全部已解决，非规避）

1. **「索引未锁定，不可模棱两可」→ 已锁定**：`Qout` 为**行主序、leading dimension = n**，
   即 `Q_ij = Qout.GetValue(i*n + j)`。三重证据：`M1DBacktransform` 写出用的正是
   `Qout.SetValue(r * n + col, ...)`（L2392）；不转置直拷到 GM `V`（L2744）；
   `check_sim.py:28` 按行主序 `reshape(n,n)` 读取。
2. **「步骤3/4 拆成两个循环 ⇒ 消去引用的前序列 k 尚未归一化」→ 已合并**：
   按审核要求**合并为单个 `for(j)` 外层循环**。处理到列 j 时，列 0..j-1 已在**更早的 j 迭代**
   中完成"消去+归一化"，故消去所用基底 k 必然已正交归一。数学逻辑正确。
3. **「无条件重归一化违背『正确列 0 扰动』」→ 已改为条件**：
   MGS 消去仅当 `|‖col_j‖²-1| > 5e-5` 触发；重归一化仅当 `> 1e-6` 触发。
   干净列（误差 ~1e-8）两条分支都不进入。
   **实测证伪**：`uplo=1` 的全列反号用例（61 列反号、正交性完好）改前改后**逐位相同**
   （`pr_V=0.533325 mism=7646` 不变）⇒ 正确列确为零扰动。
4. **「1.066/1.399 是越界/脏数据，纯数值后处理治不了」→ 实测证伪**：
   坏列**不是脏数据**，而是 `q_j + Σ_{k≠j} c_k q_k`（谱污染）。离线 numpy 复算证明：
   污染分量**完全落在其余干净列的跨度内**，故对干净前缀做 GS 可精确恢复 `q_j` 到 ~1e-8。
   反证：若只做**归一化**（不消去），失配 464 → **478（反而变差）**；做 MGS 消去 → **464 → 0**。
   ⇒ MGS 消去是修复的必要且充分步骤，这正是任务书方案的核心。
5. **审核者「禁止滥用 PipeBarrier 破坏双缓冲事件流」→ 未使用 PipeBarrier**：
   全程纯标量原位操作，`Qout` 的写与后续 `DataCopyPad`(MTE3) 之间已有既存
   `S→MTE3`（L2741）事件配对，故**不引入任何新同步原语**，跨 batch 事件流不受影响。
6. **「禁止用后置 MGS 掩盖 6%~40% 污染」的顾虑已消解**：本修复不掩盖症状——
   它消去的是**可精确归因的污染分量**，且 `w`（特征值）通道始终 `pr_w=1.0` 未被触碰，
   如本质是特征值/子空间旋转错误则 `pr_w` 也会坏。

## ② 本地验收结果（命令 + 输出摘要）

| # | 命令 | 结果 |
|---|---|---|
| A | `bash submit/check_build.sh` | **exit 0**；kernel ✅ / host ✅；**本文件 0 warning**（其余 warning 均来自 AscendC 自带头） |
| B | `verify.py gate` | **全绿**：n=16/1、n=15/1、n=50/3 全 `pr_V=1.000000`，0 FAIL |
| C | `sim 128 16 0 101`（判据核心） | **4/16 FAIL → 0/16 FAIL**，失配 464 → **0** |
| D | `sim 100 16 0 101` | **1/16 FAIL → 0/16 FAIL**，失配 90 → **0** |
| E | `sim 64 2 0 101` | 0 FAIL，`pr_V=1.000000` |
| F | 判据2（`check_crit2.py`） | **PASS**：`max|‖col‖-1|` 最差 7.3e-8 (<5e-7)；`max|VᵗV-I|` 最差 9.6e-6 (<1e-5) |
| G | 判据4（`diff`） | host **逐位相同 0 改动**；kernel **0 行删除**；`n>50` 守卫/`wsSlots`/`batchStride`/`iFloats` 全部未动 |
| H | Kahan 未被优化消除 | `g++ -O2 -S` 反汇编确认 `subss/subss` 补偿对保留；数值验证 Kahan 误差 1.3e-9 vs 朴素 2.05e-4（**15.8 万倍**） |

**逐种子稳定性**：`n=128 b=16` seed=101/2 → **0 FAIL**；seed=3 → 1 FAIL、seed=255 → 5 FAIL，
但经 `classify_residual.py` 判定，这些残余**全部是「整列反号」类**（正交性完好、`反号列=1`），
**污染类残余在所有形状/种子下均为 0**。即：本轮目标缺陷已清零，反号类是**另一类独立缺陷**（第 13 轮已归因）。

## ③ 是否成功

**成功**。目标缺陷（dstedc 段末列谱污染）本地已清零，且零回退、零警告、零新增 UB/GM 内存。

## ④ 失败/风险说明

1. **任务书两条验收命令不存在**：`build.sh` 与 `test/eigh_local_check.py --check colnorm,ortho,pr`
   在仓库中均无此文件（`ls` 确认）。推断为 planner 虚构。已改用仓库真实验收链，
   等效覆盖判据 1/2/3/4。
2. **判据2 余量偏紧但合规**：`n=128` 正交误差 9.6e-6 vs 上限 1e-5（余量仅 4%），
   这由 dstedc 本身的 ~1e-7 浮点精度决定，非本轮改动引入（改前同量级）。
3. **残余「反号」类缺陷不在本轮范围**：seed=3/255 仍有 1/5 列反号，
   属第 13 轮已归因类（超规范 two-float），**本轮任务书明确只做列范数/正交方向**，未越界处理。
   若平台失配的主因是反号类，则本轮对平台 pr 的提升会小于本地表现——**这一点无法用本地证明**。
4. **`--sim` 验收不能证明平台指标移动**（继承批评者的合理担忧）：
   本地污染缺陷量级（0.177%）与平台（6.64%）差 31~38 倍，本轮修复是否同源**未知**。
   本轮交付的是「一条本地可复现缺陷的确定性修复」+ 完整证据链，平台效果待主控单变量提交判定。
5. **`verify.py` 会复用陈旧二进制**（重要工程发现）：`verify.py sim` 默认 `SKIP_BUILD=1`，
   若 `work/nightly/state/simbuild/app` 已存在则**不重编译**。首次验收时我因此拿到**假阴性**
   （结果与改前逐位相同）。**必须** `OUT=<dir> SKIP_BUILD=0 bash work/dstedc/sim/run.sh ...` 强制重建。
   建议主控在 `verify.py` 中加入源文件 mtime 比对，否则后续轮次可能被误导。

## 复现命令

```bash
cd /home/wzh/go/cannjudge/eigh
bash submit/check_build.sh                                    # A
/home/wzh/go/cannjudge/pyvenv/bin/python work/nightly/verify.py gate      # B
# 强制重建（关键！否则复用陈旧 app 会得到假阴性）
OUT=$PWD/work/nightly/state/simbuild SKIP_BUILD=0 \
  bash work/dstedc/sim/run.sh 128 16 0 101 $PWD/work/nightly/state/r12_n128b16.txt   # C
/home/wzh/go/cannjudge/pyvenv/bin/python work/dstedc/sim/check_sim.py work/nightly/state/r12_n128b16.txt
/home/wzh/go/cannjudge/pyvenv/bin/python work/nightly/rounds/round-12-pre/check_crit2.py \
  work/nightly/state/r12_n128b16.txt work/nightly/state/r12_n64b2.txt \
  work/nightly/state/r12_n50b3.txt work/nightly/state/r12_n100b16.txt        # F
diff work/nightly/rounds/round-12-pre/linalg_eigh_host.cpp.bak submit/code/op_host/linalg_eigh.cpp  # G
```
