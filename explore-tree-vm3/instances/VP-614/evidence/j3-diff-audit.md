# J3 — 与 N200OPT 底的 diff 审计：只含分块搬运

## 底复核
```
md5sum vN200opt-20261020/linalg_eigh_kernel.cpp = 936c99bc07bfcf0d9e929e7e260d529c   (166,024 B)  ✓ 与任务书标注一致
md5sum variants/W25-V614-n200tile/op_kernel/linalg_eigh.cpp = 44f062bdd6be852662dae8296663432c (168,803 B)
md5sum variants/W25-V614-n200tile/op_host/linalg_eigh.cpp   = 3ff5efbe5464a7ee699775c6f6a66d36 (4,442 B)
md5sum vN200opt-20261020/linalg_eigh_host.cpp               = 3ff5efbe5464a7ee699775c6f6a66d36  ⇒ host 与底**逐字节相同**，0 diff
tiling.h / tiling_key.h 与基线逐字节相同（ed1cec16 / c6c571dd）
```

## diff 统计（`evidence/j3-diff-audit.py` → `evidence/j3-diff-audit.json`）
```
hunks=5  added=76  deleted=33   (3208 → 3251 行)
```
| # | 变更位置（变体行） | 所属 | 内容 | 性质 |
|---|---|---|---|---|
| 1 | L59-63 | 文件作用域 `struct TfCtx` | 新增字段 `int64_t blkRows`（0 ⇒ 逐行退化） | 纯参数传递 |
| 2 | L2414-2472 | `M1DTridiagGm` | ①/② 两趟逐行 DMA → **BR 行块连续 DataCopyPad**；新增 `rowBytes/rowStrideB/rowSlots/BR` 几何量 | 搬运 |
| 3 | L2867-2902 | `Process()` | `aRows` n>128: 8 → **32**（A 搬入/Q 回写 25→7 @n=200）；新增 `blkRows` 由 UB 余量反算（=80 @n=200）；`tBktFloats=max(bktFloats, blkRows·n·2)` | 搬运 / 预算 |
| 4 | L2941-2948 | `Process()` | `InitBuffer(tBkt, tBktFloats)`（tBkt 与 AB 行块缓冲分时复用）；`smallFloats` 定义上移（值不变） | 缓冲布局 |
| 5 | L3088 | `Process()` | `TfCtx tGm{..., blkRows}` 多传一个字段 | 参数传递 |

`diff -u` 全文：`evidence/n200tile-vs-n200opt.diff`（7,351 B）。

## 数值路径「未改」的逐条证明
脚本检出 5 条被删的 `tf_*` 语句，全部是**同一表达式随行号索引重命名而搬入新循环体**，非数值改写：

| 原（N200OPT，逐行 i） | 变体（行块 i0..i0+rows） | 等价性 |
|---|---|---|
| `acc = tf_add(acc, tf_mul(tf_get(cRow, rowBase + j), M1V2(j)));` | `... tf_get(cRow, ob + j) ...`，`ob = rowBase + r*rowSlots` | `rowBase=0` 是常量单行缓冲基址（L2377）；原版每次循环该行都落在 UB 偏移 0，新版第 r 行落在 `r*rowSlots`。块内 r 与 h 的映射一一对应，行内 `j` 仍 0→act 升序，浮点算子与顺序完全相同 |
| `M1U2_SET(i, tf_mul(acc, beta));` | `M1U2_SET(i0 + r, ...)` | `i ≡ i0+r`，块遍历 `i0 += BR` 覆盖同一集合 [0,act) 且**升序** |
| `d1 = tf_mul(M1U2(i), M1V2(j)); d2 = tf_mul(M1V2(i), M1U2(j));` | `d1 = tf_mul(M1U2(i0 + r), ...); d2 = ...` | 同上 |
| `tf_set(cRow, rowBase + j, tf_sub(cur, tf_add(d1, d2)));` | `tf_set(cRow, ob + j, ...)` | 同上 |

**行间无数据依赖**：`acc` 每行独立（只读 V 与自己的行），`M1U2_SET` 只写自身下标，pass② 每行只改自己那一段 AB 行 ⇒ 分块只改变「同一批行进入 UB 的时机」，不改变任何浮点运算序列。
**未触及**：`M1DDlaed*` / `M1DMerge*` / 旋转段 / `M1DBacktransformGm` / `M1D*` 其余函数 —— diff 只有 5 个 hunk，均在上表所列位置（脚本按 hunk 起始行回查所属函数）。

## 分块后 DMA 计数（同一脚本的运行时求值）
| 项 | N200OPT（R=1 逐行） | W25-V614（R=80） | 倍率 |
|---|---|---|---|
| tridiag DMA/batch @n=200 | 59,697 | **1,068** | 55.9× |
| bkt DMA/batch @n=200 | 398 | 398（未改） | 1× |
| A 搬入 / Q 回写 | 25 / 25 | **7 / 7**（aRows 8→32） | 3.6× |
| w / 小段镜像 | 1 / 1 | 1 / 1 | 1× |
| **总计/batch @n=200** | **60,147** | **1,482** | **40.59×** |
| 总计/batch @n=256（附带） | 98,493 | 2,670（R=56） | 36.89× |

公式：`tridiag = Σ_{k=0}^{n-3} 3·ceil((n−k−1)/BR)`（pass① 1 读 + pass② 1 读 + 1 写）；`BR = floor((188416 − reserved)/(n·2·4))` 向下取整到 8，n=200 时 `reserved=51,328` ⇒ `avail=137,088` ⇒ `137088/1600=85` ⇒ **BR=80**。
与 VP-608 事实（facts.jsonl：tridiag 60,147→1,482、R=80、UB 179,328 B）**完全一致**。

## 结论
J3 满足：diff 仅 5 处、全部落在「块搬入/块写回 + 缓冲与行数预算 + 参数传递」，数值核心零改动；分块使每 batch DMA 60,147 → 1,482（40.59×）。
