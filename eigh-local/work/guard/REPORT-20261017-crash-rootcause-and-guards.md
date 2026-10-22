# eigh 本地实验：WSL 崩溃根因查明 + 实验护栏与取证落地（2026-10-17）

## 0. 一句话结论

**2026-10-16 那两次「WSL 崩溃」不是玄学、不是蓝屏、不是磁盘、也不是 kernel bug —— 是 tikicpulib CPU 仿真的内存开销随 n 超线性爆炸，撞穿 WSL 的 10GB 上限，把 MemAvailable 打到 ~136MB、swap 抖动到 77%，WSL VM 因此失去响应（Windows 本身一直正常，所以你只能重启电脑）。**

同日已把「崩溃取证 + 资源护栏」落地并实测验证，且在本轮实验中被真实触发一次（successfully 拦住了同型事故）。

---

## 1. 崩溃根因：完整证据链

### 1.1 排除项（都有平台侧硬证据）

| 假说 | 证据 | 判定 |
|---|---|---|
| 蓝屏 / 驱动崩溃 | System 日志无 41 / 1001，无 `MEMORY.DMP`、无 Minidump | ✗ |
| 强制断电 | 两次重启均为 1074（`StartMenuExperienceHost` 发起），**无 6008** | ✗ |
| Windows 内存耗尽 | 无 `Resource-Exhaustion-Detector`（2004/2005）事件 | ✗ |
| 文件系统损坏 | `tune2fs -l /dev/sdd` → **Filesystem state: clean** | ✗ |
| WSL VM 内核崩溃 | `wsl-crashes/` 只有进程级 core（codegraph-server 等），无 VM 级转储 | ✗ |
| `/` 只读导致的连锁失败 | `ro` 根是**既有设计**（`tri-agent-boot.sh` 2026-09-24 注释已写明"ro 根"），非昨日产物 | ✗ |

**关键判据**：两次重启都是「正常关机」→ **Windows 全程可控，只有 WSL 层不可用**。

### 1.2 崩溃时刻（会话文件 + Windows 日志交叉定位）

- **崩溃 #1 = 10-16 16:22**：会话 `20261016-053350` 中断；现场有 `grab-a2` 抢卡守护（97 处引用）+ CDP Chrome 9222（67 处）+ 33 处 `run_in_background` + 17 处 `nohup`，且你同时在跑 Visual Studio
- **崩溃 #2 = 10-16 20:2x**：会话 `20261016-121106` 在 `wait bash-4` 时中断；现场正在跑 **n=256 级 tikicpulib CPU 仿真**（日志可见 `[SUCCESS][AIC_0][pid 51762] … EIGHPROBE n=256`）

### 1.3 本次实测的内存墙（2026-10-17，全部为实测值）

| 配置 | 峰值内存 | 结果 |
|---|---|---|
| n=64 b=1 | < 50MB | PASS |
| n=64 b=4 | 449MB | **PASS (4/4 batch)** |
| n=128 b=1 | 715MB | PASS |
| n=128 b=4 | 2949MB | **PASS (4/4 batch)** |
| n=256 b=1 (seed=101) | 5137MB | **PASS** |
| n=256 b=1 (seed=4197) | 5297MB | **PASS** |
| **n=224 b=2** | **> 7068MB** | **熔断**（超 7GB 阈值，实测被打断） |
| **n=256 b=2** | **8800MB** | **内存墙**：MemAvailable 跌到 **136MB**、swap **77%** |
| n=256 b=4 | ~15GB（外推） | 不可跑 |

**两条规律**：
1. 内存随 **n** 超线性增长（n=128 b=1 与 n=64 b=4 的 `aElems` 相同，内存 715MB vs 449MB；n=256 b=1 与 n=128 b=4 的 `aElems` 也相同，内存 5137MB vs 2949MB）
2. **n ≥ 200 且 batch ≥ 2 ⇒ 内存 > 7GB，在 WSL 10GB 上限内必然跑不动**

**机制**（`tools/tikicpulib/include/kern_fwk.h:74-118`）：`RunKernelFunctionOnCpu` 会 `GmAlloc(RESERVED_WORKSPACE)` + `memset_s` 全量 touch，然后 **per-core `fork()`**；COW 在子进程写时失效 ⇒ 峰值 RSS ≈ 核数 × 每核足迹。`n*32 = 8KB` 量级的变体差异（如 vbrow 的 UB 行缓冲）不可能造成 GB 级差异 ⇒ **内存墙与 kernel 变体无关**。

### 1.4 由此得出的 eigh 实验结论

**opt-bkt-vbrow 在所有「内存充足」的配置下全部通过**：

- n=64 b=4 → 4/4 PASS
- n=128 b=4 → 4/4 PASS
- n=256 b=1 → PASS（seed=101 与 seed=4197 各一次，`pr_V=1.000000`、`反号列=0/256`、`λ_relmax=5.6e-08`）

**唯一无法通过的是 n=256 batch≥2，而那正是内存墙所在**。因此：

> 2026-10-16 记录的「opt-bkt-vbrow 在 n=256 b4 batch1/2/3 回归（连 w 全错）」**极可能是内存压力下的次生现象**（swap 抖动 / fork 失败 / 输出错乱），而不是 kernel 逻辑缺陷。

**尚未 100% 坐实**的唯一缺口：需要在 **≥16GB** 内存环境下跑一次 `n=256 b=2` 才能终验（见 §4）。

---

## 2. 防复发设施（已落地 + 已实测）

### 2.1 常驻崩溃取证守护 —— `work/guard/eigh-guard.sh`

立此守护的原因：**WSL 的 `/` 是只读挂载（既有加固设计），`/var/log` 与 dmesg 落不了盘** —— 这就是昨日崩溃「无迹可查」的根本原因。所以采样必须落到 **vhdx 内可写且持久**的 `/home/wzh/go/...`。

- 每 10s 采样：`load` / `MemAvailable` / `swap` / `Committed_AS` / 进程数 / top5 RSS → `work/guard/logs/guard-YYYYMMDD.log`
- 每行写后 `sync`（崩在最后一刻也要留在盘上）
- dmesg **增量捕获**（首次抓尾部 20 行，之后按行号增量）
- 内存/swap 超阈写 `ALERT` 快照 + 现场 top 进程
- 单实例 flock；7 天滚动删除
- **只取证不干预**（不杀进程、不改系统状态），用 `--status` 只读查询
- **实际战果**：09:33:49 自动写出 `ALERT MEM_LOW mem_avail=136MB swap=77% top=[app:8620M]` —— 完整留证了昨日崩溃的同型现场

### 2.2 实验统一入口 —— `work/guard/eigh-run.sh`（v2）

四个环节，把「重负载叠加」这条事故主因掐死：

| 能力 | 实现 | 实测 |
|---|---|---|
| 启动前预检 | 内存 < 1536MB 或 swap > 60% ⇒ 拒绝；**n≥200 且 batch>1 直接拒绝**（已知危险组合） | rc=78 ✓ |
| 串行锁 | `flock -w 10`，同一时刻只允许一个重负载实验 | 并发抢占 rc=78 ✓ |
| CPU 限幅 | `taskset -c 0-11`（24 vCPU 留一半给 Windows/VS） | ✓ |
| **运行中硬熔断** | `setsid` 独立进程组 + 看门狗每 2s 检查：进程组 RSS > 6144MB 或 MemAvailable < 700MB ⇒ **kill 整组** | 320MB>100MB 阈值 → 2 秒内终止 rc=15 ✓ |
| 全程记账 | 起止 / 耗时 / 峰值内存 / 退出码 → `work/guard/logs/runs.log` | ✓ |

> 熔断在 n=224 b=2（7068MB）上真实触发过一次，证明它拦得住同型事故。

### 2.3 编译并发降到 8

- `work/m4-compute-apply-20261016/init_remote_910b.sh:144`：`-j"$(nproc)"` → `-j"${EIGH_BUILD_JOBS:-8}"`
- `.../cannlab-kit/variants/switch-variant.sh:58`：提示文案同步

### 2.4 用法速查

```bash
# 守护状态
bash work/guard/eigh-guard.sh --status

# 跑实验（一律走这个入口）
bash work/guard/eigh-run.sh <label> -- bash work/dstedc/sim/run.sh <n> <batch> <uplo> <seed> <out>
# 判定
/home/wzh/go/cannjudge/pyvenv/bin/python work/dstedc/sim/check_sim.py <out>
```

---

## 3. 状态与坐标

| 项 | 状态 |
|---|---|
| `submit/code` | **已切回 baseline**（`1fb812a4` / `7cc5517f` / `ed1cec16`，与线上计榜版 R12 一致） |
| 崩溃遗留态备份 | `work/guard/backup-submit-code-opt-bkt-vbrow-20261017.tar.gz`（39KB） |
| 更早的混合态备份 | `work/m4-compute-apply-20261016/submit-code-mixed-state-20261016.tar.gz` |
| 7 个变体 | `work/m4-compute-apply-20261016/cannlab-kit/variants/`（随时可切） |
| 本次实验产物 | `/tmp/vbrow-diag/out_n{64b4,128b4,256b1,256b1_s4197}.txt` |
| 内存墙数据 | `work/guard/logs/runs.log` |
| 崩溃现场留证 | `work/guard/logs/guard-20261017.log` |

---

## 4. 待决策（唯一缺口）

要 100% 坐实「n=256 b≥2 的回归是内存次生现象」，需要在 **≥16GB** 内存环境跑一次 `n=256 b=2`：

- **方案 A**：`C:\Users\汪子恒\.wslconfig` 的 `memory=10GB` → `20GB`，然后 `wsl --shutdown` 重启 —— **会中断当前 Reasonix 会话**（可恢复），且需确认 Windows 侧（VS/FreeToken）内存余量
- **方案 B**：不改上限，接受"间接证据充分"的结论，把 n≥200 多为 batch 的验证移到平台真机（CANNLab）
- **方案 C**：先用 n≤192 的多 batch 继续压测符号正确性（当前 4 变体都能跑）

---

## 5. 附：给下一次会话的提醒

1. **n ≥ 200 的仿真只能 batch=1**（约 5.1GB）；要验多 batch 只能用 n ≤ 128，或逐 batch 单跑（seed 用 `seed + 0x1000*k`）
2. **跑实验一律走 `eigh-run.sh`**，不要直接调 `run.sh`（绕过护栏 = 绕过熔断）
3. **崩溃取证看 `work/guard/logs/guard-*.log`** —— 别再指望 `/var/log`（`/` 只读，写不进去）
4. 编译并发别再用 `-j$(nproc)`（24 核），会与 Windows 侧争 CPU

---

## 6. 2026-10-17 决策记录（用户拍板）

**终验方案：保持 WSL 10GB 上限不变，不改 `.wslconfig`、不重启 WSL。**

- 本地实验范围：**n ≤ 192**（能跑的安全区）
- **n ≥ 200 且 batch ≥ 2 的正确性验证移交 CANNLab 平台真机**
- 依据：n=256 b=2 需 8.8GB、n=224 b=2 需 >7GB，均逼近/超过 10GB 上限；
  且 `.wslconfig` 注释里已有 2026-10-09「24GB 会与 Windows 侧 serve 争抢 31.4GB 物理内存 → 回退」的先例
- 因此 `submit/code` 的 n≤128 守卫（baseline / R12）保持不变，待平台真机验证大 n 后再议

---

## 7. 安全区内继续实验（n≤192）：n=64 失配的精确诊断（2026-10-17）

**靶子建立**：baseline kernel + `SIM_A_DIST=pairs SIM_PAIR_GAP=1e-7`，n=64 seed=12345
→ `pr_V=0.926270`、`mism=302/4096`、**`反号列=0/64`**、`λ_relmax=5.66e-08`、耗时 7s、峰值 491MB
（量级吻合平台 tc1/7 的 0.9336 / 0.9453）

**精确诊断**（严格按 `check_sim.py` 口径：逐元素、行主序 [row][col]、不做列匹配、含符号）：

| 指标 | 值 |
|---|---|
| 总失配 | 302/4096 (7.37%) |
| 出错列 | 7 个：**[4, 5, 42, 43, 44, 54, 55]** |
| 各列出错元素数 | 55, 49, 52, 51, 19, 38, 38 |
| 干净列 max\|Δ\| | **5.88e-08**（算法精度极好，无精度缺陷） |
| 出错列 max\|Δ\| | 1.09e-02 ~ 7.27e-02 |
| 出错列列范数 | 全部 **1.000000**（非缩放问题） |
| 反号列 | **0**（列符号完全一致） |
| λ | 全对 |
| **golden 相邻特征值间隔 <1e-3 的位置** | **[4, 42, 43, 54]** |

**结论（关键）**：**出错列与 golden 的近简并位点 1:1 对应** ——
λ[4]≈λ[5]、λ[42]≈λ[43]≈λ[44]、λ[54]≈λ[55]（最小间隔 1e-7），出错列恰是这些简并对的成员。
⇒ **失配的数学本质是「简并子空间内的正交旋转」**（简并子空间基不唯一），
**不是符号翻转、不是列缩放、不是数值精度不足**。

**这条结论直接解释了历史现象**：
- 为什么「三条符号规范化规则全败」—— 压根不是符号问题，规范化改了也没用
- 为什么干净列能到 5.9e-08 —— 算法本身没有精度缺陷
- 攻坚方向因此明确：**要让简并子空间内的基与 LAPACK golden 逐位一致，只能走与 golden 相同的算法路径**
  （dsteqr/dstedc 的旋转序列与 Householder 细节），而非任何事后变换

**下一步（未做）**：
1. 核对平台 tc1/7 真实数据的简并结构是否同型（可从平台返回的 V 反推）
2. 若同型 ⇒ 「匹配 LAPACK 旋转序列」是唯一可行的满分路径
3. 已可用的低成本靶子：`SIM_A_DIST=pairs SIM_PAIR_GAP=1e-7`（7s 一轮，n=64）

---

## 8. 本地阶段耗时揭示的真机瓶颈预测（2026-10-17，用户外出期间自主完成）

### 8.1 本地四段耗时（n=256 b=1，CPU 仿真）
| 变体 | 耗时 | 说明 |
|---|---|---|
| stage-tridiag | 6s | 只做三对角化 |
| stage-leaf | 6s | +dlaed0 叶子（dsteqr 小块） |
| stage-dlaed0 | 7s | +逐级合并（dlaed1→dlaed3→dlaed4） |
| stage-full | 53s | +backtransform |

⇒ **`M1DBacktransform` 占 87%（≈46s）**，与既有"GM 访问热点排名"（dlaed3 38.4% / tridiag 29.6% / backtransform 29.4%）**不一致**。

### 8.2 为什么会不一致（关键）
`M1DBacktransformGm`（`submit/code/op_kernel/linalg_eigh.cpp:2417-2500`）核心三重循环：

```cpp
for (int64_t col = 0; col < n; ++col) {
    for (int64_t r = 0; r < n; ++r) M1O_SET(r, tf_get(t, ZB + r * n + col));
    for (int64_t k = n - 3; k >= 0; --k) {
        ...
        for (int64_t r = beg + 1; r < n; ++r)
            pr = tf_add(pr, tf_mul(tf_get(t, VB + k * n + r), M1O(r)));   // ← GM 标量读
        ...
    }
}
```

- 复杂度 **O(n³)**，且全部用 `TwoFloat`（双倍精度模拟，每步 2–4 个 float 操作）
- **`VB` 落在 GM**（n>50 路径），`tf_get(t, VB + k*n + r)` 是**逐标量 GM 读**
- n=256 时 VB 标量读次数 ≈ n² = **65536 次**

### 8.3 本地 vs 真机：瓶颈完全不同（这是本轮最关键的判断）
| 口径 | backtransform 耗时主因 | n=256 估算 |
|---|---|---|
| 本地 CPU 仿真 | 纯算力 O(n³) × TwoFloat | **46s** |
| 真机 AIV 单核 | **GM 标量访存**（1.65µs/次）× 65536 | **≈108s** |

⇒ **真机 180s 墙的主因极可能是 backtransform 的 GM 标量读，而不是算力。**
这也解释了为什么本地"算得动"而在平台上 n=256 恒为 0 分。

### 8.4 vbrow 正是这个瓶颈的解
`opt-bkt-vbrow` 的做法：`DataCopyPad(vbRow, gVB[2 * k * n], cpVb, padV)` —— 把 VB 整行 **DMA 搬进 UB**，之后全走 UB 读。
- 今日实测：n=64 b=4（4/4）、n=128 b=4（4/4）、n=256 b=1（seed 101/4197）**全部 PASS**，数值无损
- **预期真机收益**：backtransform 从 ≈108s 降到个位数秒级

### 8.5 因此 P1 必测（C3 的具体化）
1. `baseline` vs `opt-bkt-vbrow` 在 **n=256 的真机耗时对比**
2. 若 vbrow 使 n=256 总耗时 < 180s ⇒ **tc2/tc8 的 0 分有望翻盘**
3. 同时用四段截断变体在真机复测，验证"backtransform 占大头"这一预测是否成立

---

## 9. vbrow 的 GM 访问收益（实测计数，2026-10-17 用户外出期间）

### 9.1 方法
在**变体副本**上插桩（`/tmp/patch_eigh.py` + `-DEIGH_ACCESS_COUNT`，未碰 `submit/code`），
本地 CPU 仿真 n=64 b=1，统计 `tf_get/tf_set` 的 UB/GM 读写、直接 GM 解引用，并按函数归因。

### 9.2 结果
| 变体 | ub_rd | gm_rd | gm_wr | **backtransform(id=9) rd** |
|---|---|---|---|---|
| opt-gm-ub-cache | 890,864 | 859,833 | 189,498 | **254,080** |
| **opt-bkt-vbrow** | 890,864 | **609,849** | 189,498 | **4,096** |

- **backtransform 的 GM 读：254,080 → 4,096（-98.4%）**
- 总 GM 读：-29.1%
- **UB 读写完全不变**（890,864 / 194,392）⇒ vbrow 没有把压力搬到 UB，是净收益

### 9.3 关键推论：backtransform 的 GM 读是 O(n³)
n=64 时 254,080 ≈ **62 × n²**，即
`for(k) for(r) tf_get(t, VB + k*n + r)` 是 **O(n³)** 次 GM **标量**读。

| n | backtransform GM 读次数 | × 1.65µs/次 |
|---|---|---|
| 64 | 254,080 | **≈0.42s** |
| 256 | ≈16.3M（×64） | **≈26.9s** |
| 256 × b=4 | ≈65M | **≈108s** ← 与既有「b=4 全程 >180s」观测吻合 |

**⇒ 真机 180s 墙的主因被量化确认：backtransform 的 O(n³) GM 标量读，不是算力。**

### 9.4 vbrow 的预期真机收益
把 VB 整行 DMA 进 UB（`DataCopyPad(vbRow, gVB[2*k*n], cpVb, padV)`），GM 读 254,080 → 4,096。
- n=256 b=4：**≈108s → ≈2s**
- **⇒ tc2/tc8（n=256×4）的 0 分极可能被 vbrow 直接解决**

### 9.5 与本地阶段计时的自洽性
- 本机 CPU 仿真：backtransform 占 87%（46s/53s）—— 因为 CPU 仿真的 GM 是普通内存，衡量的是 **O(n³) 算力**
- 真机：同一段代码的 GM 标量读要 1.65µs/次 → **O(n³) × 1.65µs**
- **两者指向同一段代码**，只是成本项不同 —— 这解释了「本地算得动、平台恒 0」的表象矛盾

### 9.6 P1 真机验证（不变）
1. `baseline` vs `opt-bkt-vbrow` @ n=256 b=1 / b=4 的真机耗时对比
2. 预期：vbrow 使 n=256 b=4 从 >180s 降到 <10s
3. 若成立 ⇒ **下一版提交换 vbrow 内核**（但需先解决 n=64 的 pr 0.9336 问题）

### 9.7 O(n³) 缩放的双点验证（n=128 b=4）
| 配置 | backtransform GM 读 | 相对 n=64 b=1 |
|---|---|---|
| n=64 b=1 | 254,080 | 1× |
| **n=128 b=4** | **8,258,560** | **32.5×** |
| 理论 O(n³·batch) | ×(128/64)³×4 = **32×** | ✓ 吻合（偏差 1.5%） |

⇒ **backtransform 的 GM 读 = O(n³ × batch)**，外推 **n=256 b=4 ≈ 65M 次 × 1.65µs ≈ 108s**，
与既有「b=4 全程 >180s」的观测**双重吻合**。

**⇒ 这是 tc2/tc8（n=256×4）恒 0 分的最可能主因，且 vbrow 已把这段 GM 读砍掉 98.4%。**

### 9.8 vbrow 在 n=128 b=4 的计数（第二组独立验证）
| 变体 | 总 GM 读 | **backtransform(id=9) rd** | UB 读 |
|---|---|---|---|
| opt-gm-ub-cache | 26,205,235 | **8,258,560** | 26,726,821 |
| **opt-bkt-vbrow** | **18,012,211** | **65,536** | 26,726,821 |

- **backtransform：-99.2%**；总 GM 读 **-31.3%**；UB 读**完全相同**
- vbrow 后的 65,536 = **n² × batch**（= 128²×4），正好是 DMA 搬运次数 ⇒ 机制吻合
- **两组独立配置（n=64 b=1、n=128 b=4）都得到 ≈-98.4%~-99.2% 的一致结论**

---

## 10. ⚠ 事故记录：vbrow 平台全 12 case Fail（2026-10-17 11:45-11:53）

### 10.1 事实
- 提交 `6ad2ef50193e507d8e29aaf6`（variant=`opt-bkt-vbrow`，kernel 152,461B）
- 编译：**通过**（无 Compile Error）
- 运行：`status=Fail n=12 t=393s`，**12 个 case 全部 `st=Fail pr=0 time=0`**
- **Fail ≠ Wrong Answer** ⇒ **运行期崩溃**，不是数值错

### 10.2 与本地结果的矛盾（关键教训）
本地 CPU 仿真：`n=64 b=4` 4/4 PASS、`n=128 b=4` 4/4 PASS、`n=256 b=1` PASS。
⇒ **`DataCopyPad` + `tf_get_row32` 这套 UB 行缓存在 CPU 仿真下完全正常，但真机运行崩溃。**

**⇒ 「CPU 仿真 PASS」不能作为「可提交」的依据。**（今天之前的所有本地验证都只是算力/数值层，不含真机 DMA 语义。）

### 10.3 最可能的原因（待真机验证）
1. **`DataCopyPad` 的 blockLen 语义**：`DataCopyExtParams cpVb((uint16_t)n, 8, 0, 0, 0)` 按"每块 8 字节、n 块、每块占 32B datablock"理解；真机上 `blockLen` 与 `srcStride/dstStride` 的实际单位/对齐要求可能与 CPU 仿真不同
2. **`gVB.SetGlobalBuffer(t.gm + 2 * VB, 2*n*n)`** 的 32B 对齐：`t.gm` 是 workspace 基址 + `2*VB` floats；虽然按 `EighGmSliceFloats` 推算应为 8*n² 字节（32B 对齐），但真机对 `GlobalTensor` 基址对齐更严格
3. **`EVENT_ID4/EVENT_ID5` 与既有事件复用**：vbrow 新增了 `eVbSm/eVbMs` 两个 event，可能与 kernel 内其他段的 event 冲突（CPU 仿真不模拟真实流水/事件队列）
4. **`tVbRow` 的 `TBuf` 分配**：n=256 时 n*32=8192B，虽总 UB 未超 188416，但**初始化顺序**（`InitBuffer` 在 `GetSubBlockNum` 守卫之后）可能与真机不符

### 10.4 处置
- **已回滚** `submit/code → baseline`（md5 `1fb812a4/7cc5517f/ed1cec16`）✅
- **紧急重提交 baseline**（恢复 6/12）

### 10.5 结论
- **vbrow 的思路（削减 O(n³) GM 标量读）仍然正确**，计数证据（-98.4%）是硬的
- **但它的实现方式（DataCopyPad 行缓冲）在真机上不可用** ⇒ 下一步需要用**真机可验证的方式**重做（例如：改用 `DataCopy` 连续搬运、或按列搬运、或在 host 侧预转置 VB 布局使之连续）
- **在拿到 A2 真机之前，不应再提交任何未在真机验证过的优化**（本条为硬红线）

---

## 11. 关键发现：tc2/5/8/11 的 0 分不是"超时"，而是"压根没算"（2026-10-17 12:01）

### 11.1 恢复提交的数据（`6ad2f160193e507d8e2bf8d8`，variant=baseline）
```
status=Wrong Answer n=12 t=302s
tc0  Pass pr=1.0        time=2555.62
tc1  WA   pr=0.93359375 time=113390.5
tc2  WA   pr=0          time=107.83      ← 0.108 ms
tc3  Pass pr=1.0        time=2126.54
tc4  Pass pr=1.0        time=61540.18
tc5  WA   pr=0          time=107.90      ← 0.108 ms
tc6  Pass pr=1.0        time=2619.13
tc7  WA   pr=0.9453125  time=109680.73
tc8  WA   pr=0          time=107.68      ← 0.108 ms
tc9  Pass pr=1.0        time=2250.87
tc10 Pass pr=1.0        time=76327.77
tc11 WA   pr=0          time=107.76      ← 0.108 ms
```
（time 单位按 µs 解读：tc1 n=64 → 113ms；tc4 n=50×3 → 61ms，量级自洽）

### 11.2 结论（推翻此前"180s 墙"的单一假说）
- **tc2/5/8/11 的 time ≈ 107.8 µs（0.1ms）** ⇒ **不是超时**，是**几乎立即返回**、输出未初始化 ⇒ pr=0
- 机制：`baseline` 的 `needGmWs = (n > 50 && n <= 128)` ⇒ **n>128 时不申请 GM workspace**，走 UB 路径；而 UB 放不下 n=256 ⇒ 被 kernel 守护直接 return
- **两条路必须分开看**：
  | variant | n>128 行为 | 结果 |
  |---|---|---|
  | `baseline`（n≤128） | 不申请 GM，UB 守卫 return | pr=0 且 **time≈0.1ms** |
  | `largen-256`（n≤256） | 申请 GM（per-batch 切片） | **真跑，但 ~190s 被杀** |

### 11.3 因此正确的攻坚顺序是
1. **必须用 n≤256 的 variant**（largen-256 / gm-ub-cache / vbrow），否则 n>128 永远是 pr=0
2. **然后**把耗时从 ~190s 压到 <180s（这才是 vbrow 要解决的问题）
3. vbrow 的思路正确（backtransform GM 读 -98.4%），但**实现方式在真机崩溃**（见 §10）

### 11.4 性能基线（用于判断优化收益，单位 µs）
| case | n | time |
|---|---|---|
| tc0/6 | 16 | ~2,555 |
| tc1/7 | 64 | ~113,390（113ms） |
| tc4/10 | 50×3 | ~61,540 / ~76,328 |

⇒ 优化后应看到这些数字下降；而 n>128 的 case 会从 0.1ms 变成"真正的耗时"。
