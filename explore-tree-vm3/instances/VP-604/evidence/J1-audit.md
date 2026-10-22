# J1 · W20-V228-colscale-lastslot kernel 的 DMA / 行块常量审计

源文件：`/home/wzh/go/cannjudge/lstsq/work/W20-V228-colscale-lastslot/code/op_kernel/linalg_lstsq.cpp`（410 行）
原始 grep 输出：`J1-audit-raw.txt`

## 1. R 常量出现处（必须同时改，否则 UB 分配与 DMA 步长不一致）

| 行号 | 代码 | 位置 | 作用 |
|---|---|---|---|
| **L57** | `const uint32_t R = 8u;` | `Process()` | 唯一决定 **UB buffer 分配大小**（tRow / tT） |
| **L114** | `const uint32_t R = 8u;   // 转置行块` | `SolveOne()` | 唯一决定 **DMA 转置循环步长**（tile 行数） |

> 注意：L57 的 R 与 L114 的 R 是**两个独立局部变量**（不同函数作用域），改一档必须两处同步改。

## 2. 依赖 R 的 UB 分配（公式 + 行号）

| 行号 | 代码 | 依赖 |
|---|---|---|
| L64 | `rowForA = (R * mN + 7u) & ~7u` | R |
| L65 | `rowForB = alignUp8(R) * mK` | R |
| L66 | `rowAlloc = max(rowForA, rowForB)` | R |
| L67 | `InitBuffer(tRow, rowAlloc*4 + 32)` | R |
| L69 | `tForA = alignUp8(R) * mN` | R |
| L70 | `tForB = alignUp8(R) * mK` | R |
| L71 | `tAlloc = max(tForA, tForB)` | R |
| L72 | `InitBuffer(tT, tAlloc*4 + 32)` | R |

与 R 无关的固定 buffer（L73-78）：`tCol`/`tC`/`tV`/`tX` = `mMp*4+32`；`tSol = (mN*mK+7)/8*32+32`；`tS = alignUp8(mN)*4+32`。

## 3. 依赖 R 的 DMA 循环（3 处）

| 行号 | 循环 | 读 | 写 |
|---|---|---|---|
| **L134-147** | A 列 inf-范数扫描（`for i0=0; i0<mA; i0+=R`） | `DataCopyPad(ubRow, A[i0..], Re*mN floats)` ×1 | 无 |
| **L150-171** | 转置 A→AT（`i0+=R`） | 同 `Re*mN` ×1 | `mN` 列 × `DataCopyPad(ws[atBase + c*mMp + i0], Re floats)`，**且同样写 at0Base**（残差副本）⇒ 2×mN 次 |
| **L196-217** | 转置 B→BT（`i0+=R`） | `Re*mK` ×1 | `mK` 列 × 同偏移写 btBase/bt0Base ⇒ 2×mK 次 |

尾部块：L135 / L151 / L197 用 `Re = min(R, mA-i0)`；`Rt = alignUp8(Re)`（L156/L202）用于 UB 上的转置列 stride。
本 shape（m=128）：R=4/8/16/32 均整除 ⇒ 无尾部块，`Re ≡ R`。

## 4. 可参数化点结论

- **唯一可参数化的是 R（转置行块）**；本 kernel 中 **tile 行数 == R，未分离**，因此「tile 行数」与「单次 DMA 搬运行数 R」是同一变量，只能做单维扫描（这正是本验证点要扫的那一维）。
- host 侧 `op_host/linalg_lstsq.cpp` 完全不引用 R（已 grep：只有 `ub_size` 取平台值、workspace 公式按 `n*mp`/`k*mp`），故变体**只需改 kernel 两行**，op_host 与 tiling 结构体不动。

## 5. 风险（必须在 J4 / notes 写清）

- L5-7 注释明确：`DataCopyPad` 的 **GM 起始地址必须 32B 对齐**，否则 `ACL_ERROR_RT_VECTOR_CORE_EXCEPTION(507035)`（真机实测）。
- 转置写回偏移 = `c*mMp + i0`（L166/167/212/213）。`mMp = alignUp8(m)` 恒为 8 的倍数 ⇒ 偏移对齐度只由 `i0` 决定：
  - **R=4 ⇒ i0 ∈ {0,4,8,12,...}，一半为 16B 对齐（非 32B）⇒ 真机 507035 风险**（本地 tikicpulib 不校验对齐，会 PASS 但不可信）。
  - R=8/16/32 ⇒ i0 为 8/16/32 的倍数（32B/64B/128B 对齐）⇒ 对齐安全。
- 本地 tikicpulib 无周期计数（记忆库 `shared:tikicpulib-no-perf-or-numerics-gate`）⇒ 10–30% time 假设本地不可验证。
