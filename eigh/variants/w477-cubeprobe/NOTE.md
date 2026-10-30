# w477-cubeprobe — 用 n=256 通道做一次 f32 Cube(Matmul) 可用性探针

**基线** `w474-n200ub`（kernel md5 `5f3914b621622546235785cc9d4efcb4`，318 524 B，真机 12/12 Pass，639 071 µs）
**本变体** kernel md5 `2889c97cec5c0e9550055277c68cee20`（329 043 B，含探针）

详见 `work/w477/REPORT.md`；生成器 `work/w477/gen477.py`。

## 它要回答的问题

910B（A2）上 **f32 Cube（Matmul，`f32f32f32`，非 HF32）到底能不能用**。
金牌队 n=256 是 **1 836 µs / 整 case（4 个矩阵）⇒ 459 µs/矩阵**，我们是 **215 351 µs / 整 case ⇒ 53 838 µs/矩阵**
（117×）。若 cube 可用就是数量级的改造（`V = Q·Y`、分块 WY 三对角化）。

判分口径 `ranking_submission_mode = latest`：一次失败就清零，所以**探针绝对不许让提交失败**。
另有一条硬约束（w475 的教训）：真机一次 Wrong Answer（ratio=1/1024）就能把成绩清零 ⇒
**探针绝不改任何输出值/特征向量，结论只编码在"跑不跑那段哑负载"的时间差里**。

| 真机读数（n=256，w474 基线 **整 case ×4 = 215 351 µs / 单矩阵 53 838 µs**） | 结论 |
|---|---|
| **整 case ≈215.4 ms（单矩阵 ≈53.8 ms）几乎不变** | cube 数值判定**通过** ⇒ **f32 cube 可用**（重大） |
| **整 case ≈217.5–219.4 ms（单矩阵 ≈54.4–54.9 ms，多 2–4 ms）** | 哑负载被付掉了 ⇒ cube 判不过 / 没跑起来（含 tiling 求解失败、MIX 未生效、cube 输出 NaN、HF32 精度不够） |
| 其它（Compile / Runtime Error 文本） | 读返回文本再判 |

## 改了什么

一个开关 `#define kCubeProbe`（`linalg_eigh.cpp` / `op_host_linalg_eigh.cpp` 各一份，**默认 1**）：

1. kernel 入口任务类型 `AIV_ONLY` → `MIX_AIC_1_2`，`Process()` 头部分出 AIC 分支
   （只有 `GetBlockIdx()==0` 且 tiling 有效才跑一次 64×64×64 cube，然后 `CrossCoreSetFlag<0x2,PIPE_FIX>(0x4)`），
   AIV 侧整体包进 `if ASCEND_IS_AIV { … }`；
2. **AIC 侧**：把输入 `A` 的头 64×64 当 A、也当 B（`n % 8 == 0` 保证 GM 行首 32 B 对齐），
   `MatmulImpl` 算 `C = A64·B64` 落到 `workspace_ + 0`（16 MB pad 区内、w474 不用的地方）；
3. **AIV 侧**：在 UB 里用**纯向量原语**算同一份 64×64 参考（64 次按行 `Muls/Axpy` + k 向 `Axpy` 累加），
   判据 `max|ΔC| ≤ 1e-4 · max|C|`（`max|C| == 0` / NaN 一律判不可用）；
4. **时间通道**：判不过 ⇒ 立刻付一份**确定性哑负载**（`Duplicate` + 60 000 次 `Axpy`（4096 点，
   alpha 用运行时值防常量折叠）+ 一次 4 KB `DataCopyPad` 到 `workspace_+128KB` 防 DCE）≈2–4 ms；
   **判过则不付**。所以"没变慢"⇔"cube 确实可用"。
5. 任何异常（tiling 求解失败、`GetSubBlockNum()!=2`、UB 预算不够、cube 输出 NaN）都走**保守分支**：
   要么不碰 flag（不会死等），要么付哑负载。**不改变任何输出值**。

## UB 账单（n=256 实测 177 056 B ≤ 188 416 B，余 11 360 B）

w474 是 160 160 B；探针 `tP` 4224 floats = **16 896 B**，只在 `n >= 64 && n % 8 == 0 && !smUb && !n2Ub`
路径申报，且预算式与原有 UB 断言**同一个表达式**（预算过不去就不申报、不做探针）。

其余 n 的账单与 w474 **逐字节相同**（hostsim 逐 buffer 实测，每块 UB）：

| n | w474 | w477-cubeprobe | 探针 |
|---|---|---|---|
| 256 | 160 160 B | **177 056 B** | 申报（+16 896） |
| 200 | 176 608 B | 176 608 B | 不申报（176 608+16 896 = 193 504 > 188 416，`probeOn=false`） |
| 128 / 64 / 16 | 76 384 / 68 704 / 4 928 B | 同左 | 不申报（`n2Ub` / `smUb` 路径） |

## 本地验证（`work/w477/`）

| 项 | 结果 |
|---|---|
| `gen477.py --probe 0` | 四个文件与 w474 **md5 全同**（`5f3914b6…` 等），可一键退回 |
| hostsim 12 case | **12/12 PASS**，运行失败 0（`平台代理 0/12` 是已知假阴性） |
| 与 w474 逐位对比 11 个 case | n=256/200/128/64/50/16 × 三种 mode × blocks=1/2/3/4/40 **全部 BIT-IDENTICAL** |
| 探针段自检（`probe_selftest.cpp`） | f32 精确 ⇒ 可用（rel 3.1e-7）；HF32 模拟 ⇒ 不可用（rel 6.9e-4）；全零/NaN ⇒ 不可用；哑负载只在"不可用"时运行 |
| UB 峰值 | n=256 **177 056 B**（hostsim 逐 buffer 实测） |

## 怎么退回

`gen477.py --probe 0` ⇔ 把两个 `#define kCubeProbe` 改成 `0`。两种途径产物**字节相同**（已断言）。

## 已知边界 / 风险

- 本地**没有 CANN SDK**，host 侧 `matmul_tiling::MatmulApiTiling` 那段只有"参考实现逐行同款"这一层证据
  （`ref/…/dhltat` 的 `chunk_scaled_dot_kkt`），编译期风险留到判分机；写法已按 w472 的编译错误逐条改正
  （`auto &ct = tiling->cubeTiling`，绝不手写 `TCubeTiling`）。
- 哑负载是 **时间通道探针**，代价是多花 2–4 ms；若真机读数落在两档之间，把 `kDummyIters` 调大即可放大差值。
- 探针写 `workspace_[0, 132KB)`（w474 的 16 MB 前垫里，用户区在 `+16 MB`），不碰主算法任何缓冲区。
- 只在 `n >= 64` 的大路径启用；n=16/15 走同一份代码但 `probeOn=false`，不付任何代价。
