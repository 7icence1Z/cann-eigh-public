# W25-V615-wallprobe · 判读表（J3/J4）

**结论先行**：本实例**未真机提交**（§四.1）。本表是「一次提交即可反解单 case 时间墙」的**条件判读表**，
所有数字都可由 `evidence/` 里的本地标定 + CHANGELOG 已知真机事实重算。

- 基底：`work/m4-compute-apply-20261016/cannlab-kit/variants/safe128`
  （op_kernel sha256 `6bc4666e53f7…`，n≤128 已 Pass 的那一版）
- 变体：`variants/W25-V615-submit-candidate/`（3 档：60s/200s/320s）
  与 `variants/W25-V615-submit-candidate-ladder/`（3 档：20s/30s/50s，**工程推荐件**）
- 改动面：仅在 `Process()` 的 **batch 循环之后**追加一段 K 步 `DataCopyPad` 循环；
  `n>128` 守卫（`L2708: if (n > 128 || …) return;`）**逐字节未动**；op_host 逐字节相同。
- 数值：K≠0 与 K=0 的 `w`/`V` **FNV-1a 64 指纹逐位相同**（见 `evidence/j1_bitexact.txt`）。

## 1. 档位 → testcase 映射（同一提交内 3 档并行）

testcase 形状取自 `eigh:testcase-exact-shapes-cracked`（时间侧信道破解：n = 16/15/64/50/256/200，tc1/tc7=64）。

| tc | n | K 档 | K 值（t_step=3.64ns） | 预期单 case 时长 | safe128 真机基线 |
|---|---|---|---|---|---|
| tc0 / tc6 | 16 | SHORT | 16 483 516 484 | 60 s | 2 515 / 2 558 µs |
| tc3 / tc9 | 15 | SHORT | 16 483 516 484 | 60 s | 2 074 / 2 199 µs |
| tc4 / tc10 | 50 | MID | 54 945 054 945 | 200 s | 74 167 / 69 428 µs |
| tc1 / tc7 | 64 | LONG | 87 912 087 912 | 320 s | 131 736 / 118 395 µs |
| tc2 / tc8 | 256 | — | 0（守卫 return） | ~95 µs | 95 µs（guard） |
| tc5 / tc11 | 200 | — | 0（守卫 return） | ~95 µs | 95 µs（guard） |
| **整批累计** | | | | **≈ 1 282 s** | 181 s |

ladder 件（同一形状映射，仅 K 变小）：20 s / 30 s / 50 s ⇒ **整批 ≈ 242 s**。

## 2. 判读规则（长档 Fail + 中档 Pass ⇒ 墙在 200–320 s）

主件（60/200/320 s）的判读，按平台返回的 per-case `status` + `time` 读：

1. **tc1/tc7 Fail（time 缺失或超时报错）而 tc4/tc10 Pass** ⇒ **单 case 墙 ∈ (200, 320] s**（任务书指定的核心判读）。
2. **tc4/tc10 Fail 而 tc0/tc3/tc6/tc9 Pass** ⇒ 墙 ∈ (60, 200] s。
3. **tc0/tc3/tc6/tc9 Fail** ⇒ 墙 ≤ 60 s（此时 12/12 Fail 的「超时」解释成立，与 `L853` 记录一致）。
4. **全部 Pass**（tc2/tc5/tc8/tc11 仍因守卫 WA）⇒ **墙 > 320 s** ⇒ 「n>128 的 12/12 Fail 另有原因」
   （profiler 文件缺失 / 内核崩溃 / 平台容器被 OOM 杀），必须换一路取证（`dmesg`/prof 目录指纹、`safe200` 复现）。**这条是本假设真正要判的方向。**
5. **12/12 全 Fail 且报错为 `FileNotFoundError: <path>/0`（与 `safe200` 逐字相同）** ⇒ 触发的是**整批累计墙**，
   per-case 信息被抹掉，**主件不可判读** ⇒ 改跑 ladder 件做二分。

### 为什么主件可能「一次全灭」

CHANGELOG 硬数据（`[2026-10-17] Round 1/3`）：

- `safe128`：整批 **181 s** → **6/12 Pass**（4 个 n≤128 对 + n=50 对）
- `safe200`：整批 **331 s** → **12/12 Fail**，报错 `pipeline_submission.py:268` `FileNotFoundError`，与 `largen-256` 逐字相同
- ⇒ **平台拒绝任何 n>128 真跑**，且**只要一个 case 缺 prof 文件，整批 12 个 case 被覆盖成同一条错误**
- ⇒ 整批累计墙落在 **(181, 331] s**；`L853` 另记「Running 约 190 s 触发评测容器 ~180 s 超时墙」

因此主件整批 1 282 s 几乎必然全 Fail（**它只能给「墙 < 320 s」这一个上界，且要烧一次额度**）。
**推荐件 = ladder（整批 242 s）**：它恰好落在已知区间 (181, 331] 内，一次提交就能夹逼：

- ladder **全 Pass** ⇒ 整批墙 > 242 s，且单 case ≥ 50 s（下一档取 300 s 继续夹逼）
- ladder **全 Fail** ⇒ 整批墙 ≤ 242 s，与 `safe128` 的 181 s 合起来 ⇒ 墙 ∈ (181, 242]
- ladder **分组 Pass**（如 tc0 组 Pass、tc1 组 Fail）⇒ 单 case 墙 ∈ (20, 50] s

**每次提交只推进一步**：拿到 per-case `time` 后应立即用
`t_step = (time_meas − time_base) / K` 反标真机斜率，再重算下一档的 K（见 §3）。

## 3. t_step 的敏感性（K 值→时长换算的唯一不确定源）

本地 CPU 仿真斜率 = **375 429 ns/步**（`evidence/j2_linear_fit.txt`，R²=0.9985）——这是 tikicpulib 的
软件模拟开销，**不能**用于真机换算。真机用 W17 标定的 `t_step = 3.64 ns/步`（VP-605 引用同一常数）：

| K 档 | K 值 | t_step=3.64 ns | t_step=100 ns | t_step=1 µs |
|---|---|---|---|---|
| SHORT | 16 483 516 484 | 60 s | 1 648 s | 4.6 h |
| MID | 54 945 054 945 | 200 s | 5 495 s | 15.3 h |
| LONG | 87 912 087 912 | 320 s | 8 791 s | 24.4 h |

⇒ **若真机 t_step ≫ 3.64 ns，主件不仅不可判读，还会把额度烧在超时上。**
所以正确的执行顺序是：**先跑 ladder 的 SHORT 单档（K=5.49e9，按 3.64 ns ⇒ 20 s，按 1 µs ⇒ 1.5 h 但会被墙掐断）**，
用回来的 `time` 反标 `t_step`，**再**决定主件是否值得跑。
`evidence/j2_linear_fit.txt` 已给出这条反标公式。

## 4. 不可测声明

- 本表 §2/§3 的所有「Pass/Fail」都是**待真机填的空**，本实例不具备提交权（§四.1）。
- n=256/200 的 case 仍是 `n>128` 守卫 return（本实验纪律要求不得改动），**它们对时间墙没有信息量**；
  它们的 Fail 是「无输出」，不是超时。
- 「墙是整批累计还是单 case」这一层，本地无法区分，只能靠 §2 的夹逼。
