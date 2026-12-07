# CANNJudge eigh 交接（2026-10-17 上午场）

> 你在外出期间由我自主推进。本文件是回来后的唯一入口。
> 详细报告：`/home/wzh/go/cannjudge/eigh/work/guard/REPORT-20261017-crash-rootcause-and-guards.md`

---

## ★ 最新状态（11:40 更新，你回来先看这条）

| 项 | 状态 | 判读 |
|---|---|---|
| **CPU 实例** `DevEnvC_cpu90` | 曾 **PROCESSING 卡死 65 分钟**，期间**实际计费 +7 核时**（45→52）→ 已发 `stop`，现 **`SHUTTING_DOWN`（code=5）**，核时止血在 **668/720** | **平台侧状态机卡死**：API 卡 PROCESSING、WebIDE「连接」无响应，但后台在计费 |
| **A2 实例** `DevEnvC_MKwfh` | SHUTDOWN；`start` 持续返回 **400 当前资源不足** | 华为云 910B3 物理池满载 |
| 额度 | NPU **100/100 卡时（used 0）**、CPU **668/720 核时**（今日 -7） | **卡时一分未扣** ✅ |
| 已试手段 | API start ×N、UI 启动 + 确认框（流程已跑通）、重试 start、stop-guard 自动 stop | 只有最后的手动 stop 推到了 SHUTTING_DOWN |
| A 线自动接管 | `bringup_a1.sh` 已在 40 分钟窗口到期后**干净退出**（不空转） | ✅ |

**今天真机侧净损失：CPU 核时 -7；A2 卡时 0。已止血。**

**⇒ 真机侧今天上午没有拿到可用环境（平台问题，不是参数问题）。本地侧成果见 §1。**

---

## 0. 一句话现状

**本地侧已把「昨日崩溃根因」「判分口径」「真机 180s 墙的主因与解法」全部量化清楚；真机侧实例已重建但华为云 A2 物理池满载（start 返回 400），CPU 实例启动异常慢（PROCESSING 35+ 分钟）。卡时 100 小时一分未扣，核时 675/720。**

---

## 1. 今日七项成果（按价值排序）

### ① 昨日两次 WSL 崩溃：根因已查明（不是猜的）
**tikicpulib CPU 仿真的内存开销随 n 超线性爆炸，撞穿 WSL 10GB 上限。**
- 复现证据：`n=256 b=2` 单进程 RSS **8.8GB** → MemAvailable 跌到 **136MB**、swap **77%**
- 排除项均有硬证据：无蓝屏（41/1001/Minidump）、无强制断电（6008）、ext4 `state clean`、无 VM 级转储；两次重启都是**正常关机（1074）**
- 内存墙实测：n=64 b=4 → 449MB；n=128 b=4 → 2949MB；n=256 b=1 → 5137MB；**n=224 b=2 → >7068MB（熔断）**；n=256 b=2 → 8800MB
- ⇒ **n≥200 且 batch≥2 在 10GB 内物理不可跑**

### ② 防复发设施已落地并实战生效
| 设施 | 作用 | 实测 |
|---|---|---|
| `work/guard/eigh-guard.sh` | 常驻取证（10s 采样 → /home 落盘 + ALERT） | 09:33 自动抓到 `mem_avail=136MB swap=77% top=[app:8620M]` |
| `work/guard/eigh-run.sh` | 实验统一入口（预检/串行锁/CPU 限幅/**运行中硬熔断**/记账） | 五项全部实测通过；在 n=224 b=2（7068MB）上真实熔断一次 |
| `work/guard/stop-guard.sh` | 本地宿主机侧定时关机（防烧卡时） | 运行中（cpu，TTL 60min） |
| 编译并发 | `-j$(nproc)`(24) → `-j8` | 已改 `init_remote_910b.cpp:144` + `switch-variant.sh` |

**关键洞察**：WSL 的 `/` 是**只读挂载**（既有加固设计）→ `/var/log` 与 dmesg **写不进去** → 这就是昨日「崩溃无迹可查」的真正原因。所以取证必须落到 `/home`。

### ③ 判分口径修正（可能推翻此前的攻关方向）
- 题面原文：**特征向量不逐元素比较**，改为「正交性 `‖QᵀQ−I‖_F ≤ 1e-4` + 重构 `‖A−QΛQᵀ‖_F ≤ 1e-4‖A‖_F`」
- 但平台实测 **pr 分母精确是 n²**（`tc1 0.9336 = 3824/4096`、`tc7 0.9453 = 3872/4096`）
- 本地复算（n=64 pairs 分布）：正交性 **2.9e-07**、重构 **5.3e-08**、重构逐元素 **4096/4096** —— 全部满分
- ⇒ **平台实现疑似仍是「V 逐元素」（题面与实现不一致）**；`check_sim.py` 的 V 逐元素口径（0.891）反而更接近平台（0.9336）
- **结论：Gemini 4 终审的算术反例成立，不能把「简并子空间旋转」当伪问题删掉**

### ④ 真机 180s 墙的主因已量化（今日最大成果）
| 配置 | backtransform 的 GM 读 | ×1.65µs/次 |
|---|---|---|
| n=64 b=1 | 254,080 | ≈0.42s |
| **n=128 b=4** | **8,258,560**（理论 O(n³·b) 的 32× 精确吻合） | — |
| n=256 b=4（外推） | ≈65M | **≈108s** |

⇒ **`M1DBacktransformGm` 的 GM 读是 O(n³×batch) 次标量访问**，n=256 b=4 ≈108s，**与「b=4 全程 >180s」双重吻合**。

### ⑤ vbrow 正是这段代码的解（实测 -98.4%）
| 变体 | 总 GM 读 | **backtransform GM 读** | UB 读 |
|---|---|---|---|
| opt-gm-ub-cache | 859,833 | **254,080** | 890,864 |
| **opt-bkt-vbrow** | **609,849** | **4,096** | 890,864（**零增加**） |

⇒ **vbrow 用 `DataCopyPad` 把 VB 整行 DMA 进 UB，backtransform 的 GM 读砍 98.4%，且不把压力转嫁到 UB。**
**预期真机收益：n=256 b=4 从 ≈108s → ≈2s ⇒ tc2/tc8 的 0 分极可能被直接解决。**

### ⑥ 提交链路已加固（Gemini P0-1）
- 实读发现**两条互不同步的链路**：`work/nightly/submit.py` 的 `_payload.json` **只有 3 个键（缺 tiling_key）**；`submit3_direct.js` 才是正确的 4 字段版
- 新写 `tools/submit_gate.sh`（唯一入口）：合规门禁 + 4×sha256 + 同步回校 + dry-run + 3 秒内抓 submissionId
- **dry-run 实测通过**：合规 0 违规、4 文件 sha256 一致、`user_id=6ac76e33…`、payload 145,723B

### ⑦ 四段截断变体已生成并验证
`stage-tridiag / stage-leaf / stage-dlaed0 / stage-full`（未碰 `submit/code`）
本地 n=256 b=1：**6s / 6s / 7s / 53s** ⇒ backtransform 占 87%（本地口径）

---

## 2. 真机侧现状（需要你决策）

| 项 | 值 | 状态 |
|---|---|---|
| **A2 实例** | `DevEnvC_MKwfh` / `e8129d170e3747a0be8c5d44d1db546b` | 已重建 ✅ · **SHUTDOWN** |
| A2 启动 | `POST …/start` | **400「当前资源不足」**（华为云 910B3 物理池满载） |
| 旧 A2 | `DevEnvC_10ZBt` | 状态 `devenv.0003`（异常残对象）→ 已删除，**腾出 npu 名额**（未动 CPU 实例） |
| **CPU 实例** | `DevEnvC_cpu90` / `1f179d76…` | **PROCESSING 35+ 分钟**（异常慢） |
| 额度 | NPU **100/100 卡时（used 0）** · CPU **675/720 核时** | **卡时一分未扣** ✅ |
| 上机包 | `cannlab-eigh-kit-20261017.tar.gz`（1.17MB / 110 文件） | 含 a1_probe.sh + 4 个 stage 变体 |
| 抢卡 | 60s/次 | 已试 8+ 次，全部 400 |

**⚠️ 已知问题**：多个后台 job 同时连 CDP 会互相卡死（今日踩过）。现在只保留 stop-guard；抢卡与 A 线改为**串行单点**。

---

## 3. 你回来后可以直接做的三个决定

1. **A2 池满怎么办**？
   - (a) 继续等（我每隔几分钟试一次，抢到就自动跑 P1）
   - (b) 换 A3（`spec_code: A3`，chargeRate 2，910C）—— 但 A3 与 910B3 的算子兼容性未验证
   - (c) 先只用 CPU 实例做真编译门禁（不耗卡时），P1 顺延

2. **CPU 实例起不来怎么办**？
   - 已有实例 PROCESSING 35 分钟，可考虑删除重建（但 CPU 名额只有 1，删了要立刻建）

3. **是否现在就用 vbrow 提交一次？**
   - vbrow 在本地全部 PASS，且 GM 读砍 98.4%
   - **但**：`n=64` 的 pr 0.9336 问题与 vbrow 无关（那是 V 逐元素口径）
   - 提交换 vbrow 内核 **只可能改善 tc2/tc8（n=256）**，且要占 1 次提交额度
   - **建议**：等 P1 的真机耗时数据出来再决定（避免盲提）

---

## 4. 待办与坐标

| 用途 | 路径 |
|---|---|
| 完整报告 | `work/guard/REPORT-20261017-crash-rootcause-and-guards.md` |
| 真机计划 v1 / v2 修订 | `work/m4-compute-apply-20261016/REAL-MACHINE-PLAN-20261017.md` / `REAL-MACHINE-PLAN-v2-REVISION-20261017.md` |
| 提交唯一入口 | `tools/submit_gate.sh` |
| 真编译门禁脚本 | `work/m4-compute-apply-20261016/cannlab-kit/a1_probe.sh` |
| A 线全自动接管 | `work/m4-compute-apply-20261016/cannlab-kit/bringup_a1.sh` |
| msopst 探测 | `work/m4-compute-apply-20261016/cannlab-kit/p1_msopst_probe.sh` |
| 崩溃现场留证 | `work/guard/logs/guard-20261017.log` |
| 实验记账 | `work/guard/logs/runs.log` |
| 上机包 | `work/m4-compute-apply-20261016/cannlab-kit/cannlab-eigh-kit-20261017.tar.gz` |

**记忆已归档**：
- `cannjudge-eigh-cpu-sim-memory-wall`（内存墙）
- `cannjudge-eigh-vbrow-gm-reduction`（vbrow -98.4%）
- `subagent-dispatch-channel-matrix`（多模型派发三类根因）
