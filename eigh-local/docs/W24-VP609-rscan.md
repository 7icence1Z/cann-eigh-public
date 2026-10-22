# W24-VP609 · eigh 转置块 R 参数扫描（R=4/16/32）

**日期**：2026-10-20 · **实例**：VP-609（W24 / E4）· **基线**：`submit/code`（md5 `936c99bc07bfcf0d9e929e7e260d529c`，3208 行，未被修改）
**范围**：纯静态 + 本地语法编译。**未提交真机**（由 `submit/worker.py` 串行提交）。

## 0. 一句话结论

kernel 里**不存在** `const uint32_t R`——"转置块 R"的实体是两处硬编码魔数 `16`（`M1DBacktransformGm` 的列块宽）。
三变体 R=4/16/32 全部编译 rc=0，R=32 的 UB 峰值 84928 B（n=200），**远未撞 196608 B 悬崖**；
但 R 能减少的只有 VB 行 DMA 次数（2574→1386），绝对量 **1.90 MB / ≤11.9 ms**，占 n=200 单 case 75 s 的
**≤0.016%** ⇒ **"n≥128 的 time 主因是转置块→DMA 次数"这一假设预期被否证**，三档 time 不可分辨。

## 1. R 的定位（J1）

| 项 | 基线行号 | 内容 |
|---|---|---|
| 前向声明 | L2481–2482 | `M1DBacktransformGm(..., int64_t CB)` |
| **调用点（魔数 16 #1）** | **L2487** | `M1DBacktransformGm(t, ZB, VB, TB, n, qGm, 16);` |
| 定义 | L2533–2534 | `..., __gm__ float* qGm, int64_t CB) {` |
| 使用 1 | L2537 | `outBase = 0`（CB·n 个 TwoFloat 的列块 out 缓冲） |
| 使用 2 | L2538 | `vRowBase = CB * n`（1 行 VB） |
| 使用 3 | L2542 | `for (col0 = 0; col0 < n; col0 += CB)` |
| 使用 4 | L2543 | `cb = min(n - col0, CB)` |
| ZBT 列 DMA | L2546 | 每列 1 次 `DataCopyPad`（n 个 TwoFloat），共 n 次，与 R 无关 |
| VB 行 DMA | L2552–2559 | **在 col0 循环内部**：每列块重扫 k=n-3..0 ⇒ `ceil(n/R)·(n-2)` 次 |
| **UB 缓冲（魔数 16 #2）** | **L2852** | `bktFloats = (n>128) ? (16*n*2 + n*2) : 4` |
| 共享 buffer 绑定 | L3048 | `TfCtx tGm{…, (n>128) ? &Bkt : nullptr, …}` ⇒ `t.ub2 = Bkt` |
| 另一使用者 | L2374 | `M1DTridiagGm` 的 `raw = *t.ub2`，只需 2n floats |

**改 R 不改变数值路径**：CB 只切列的分块粒度。每列的运算序列是固定的（k 从 n-3 降序、内层 r 升序），
写回目标恒为 `qGm[r*n + (col0+c)]`，`outBase/vRowBase` 是列块内的局部偏移。⇒ 任意 R 下每个输出元素的
计算序列逐步相同（逐位一致）。**但 R 与 `bktFloats` 必须同步改**，否则 R=32 时 out 缓冲 `32·n·2+n·2`
超出按 16 分配的 tBkt。`M1DTridiagGm` 的需求（2n floats）恒被 `R·n·2+n·2` 覆盖。

## 2. 三变体与编译（J2）

目录 `work/W24-V609-rscan/{r4,r16,r32}`，各自复制 `submit/code` 的 `op_kernel/`+`op_host/`，
只改三行：新增 `const uint32_t R = N;`（L19）、调用点实参 `16 → R`（L2496）、`bktFloats` 乘数 `16 → R`（L2861）。

```
bash work/W24-V609-rscan/build.sh work/W24-V609-rscan/r{4,16,32}
```
（与 `submit/check_build.sh` 逐字一致，仅把 `D` 指向变体目录）

| 变体 | kernel | host | rc | warning |
|---|---|---|---|---|
| r4 | OK | OK | **0** | 19（与基线集合完全相同） |
| r16 | OK | OK | **0** | 19 |
| r32 | OK | OK | **0** | 19 |

## 3. UB 占用与理论 DMA 次数（J2/J3）

| n | R | tBkt | UB 合计 | 余量(196608) | 守卫 | DMA 总 |
|---|---|---|---|---|---|---|
| 200 | 4 | 8000 | 40128 | 156480 | pass | 10100 |
| 200 | 16 | 27200 | 59328 | 137280 | pass | 2774 |
| 200 | 32 | 52800 | **84928** | **111680 (56.8%)** | pass | **1586** |
| 256 | 32 | 67584 | 102144 | 94464 | **n>200 挡** | (2288, 不执行) |

DMA 次数 = `n`（ZBT 列，与 R 无关）+ `ceil(n/R)·(n-2)`（VB 行，受 R 影响）。
`TransposeGm`（L2521–2528）是 **4n² = 160000 次标量 GM 访问、0 次 DMA**，与 R 无关。

**R 上限**：n=200 下 `1600R + 1600 + 32128 ≤ cap` ⇒ 硬件 196608 给 **R≤101**、kernel 自设
`EIGH_UB_USABLE=188416`（`linalg_eigh_tiling.h:7`）给 **R≤96**。R>n 后 `ceil(n/R)=1` 无额外收益，
故有效扫描区间其实是 **R∈[16,96]**。

## 4. 预期 time 表与判读规则（J4）

锚点（实测）：`CHANGELOG.md:912` safe200 整批 331 s，n=200 两 case 各约 **75 s**；
`CHANGELOG.md:885` tc2/5/8/11 守卫生效 time **95 µs**、pr=0。

**表 A · n=200,b=2**

| R | VB_DMA | DMA 总 | DMA 字节 | 预期 time | 偏移 |
|---|---|---|---|---|---|
| 4 | 9900 | 10100 | 16.16 MB | 75073 ms | +73 ms（@10µs/次） |
| 16 | 2574 | 2774 | 4.44 MB | 75000 ms | 基线 |
| 32 | 1386 | 1586 | 2.54 MB | 74988 ms | −11.9 ms |

**表 B · n=256,b=4**：`if (n > 200) return;`（L2860）与 `ubFloats*4+iFloats*4=271424 > 188416`（L2855）
双重挡掉 ⇒ **不执行**，time=95 µs、pr=0，**R 无可比性**。要测须先放开这两道守卫（属大 n dstedc 路线，非本实例范围）。

**判读规则**（任一条不满足即否证假设）：
- R1 严格单调：`time(R=4) > time(R=16) > time(R=32)`；
- R2 显著性：`Δtime(R=4→R=32) > 1% × time(R=16)` ⇒ n=200 需 > **750 ms**；
- R3 双形状同向（n=256 须先放开守卫，否则不适用）；
- R4 精度不退化：`pr_V/pr_w` 与基线逐 case 相同。

**静态上界决定预期**：R 可影响的绝对量为 1188 次 DMA × 1600 B = **1.90 MB**；10 µs/次的极悲观下发开销
也只 11.9 ms（0.016%），物理搬运（10 GB/s）0.19 ms（0.00025%）。**≪ R2 的 750 ms 阈值** ⇒ 三档预期不可分辨。

## 5. 建议

1. **本假设的 3 发真机额度建议不发**（R 扫描不可能出现 >1% 的单调差）。
2. 与 R 无关的两项才是与 75 s 量级匹配的成本：`TransposeGm` 的 4n² 标量 GM 访问、bkt 内层 **n³=8×10⁶**
   次 two-float 标量运算 ⇒ 若要做转置相关优化，方向应是"把 O(n²) 标量转置换成按行块 `DataCopyPad`"
   （即 M3），而不是调列块宽 R。
3. 这与 lstsq 侧的既有结论同构（真机瓶颈是标量访存次数，存储/搬运介质路线实测负收益）。

## 6. 复现

```bash
W=/home/wzh/go/cannjudge/eigh/work/W24-V609-rscan
for r in 4 16 32; do bash $W/build.sh $W/r$r; done      # 三次 rc=0
python3 /tmp/vm3-VP-609-ubcalc.py                        # UB / DMA 核算
python3 /tmp/vm3-VP-609-j4b.py                           # 预期 time 表
```
