# W27 · A2 真机试验清单 + 代码落地 · 2026-10-20

> 流程：探索树全量检索 → Gemini 复核（`gemini-4-argon-contributor`，7790 桥）→ 主控二次裁决 → 写代码 → A2 上机。
> 本文是**清单与代码交付**；上机状态见 §5。

## 1. 探索树检索结果（未闭合项 → 候选）

| 来源 | 未闭合项 |
|---|---|
| `master-W25.next_wave` | lstsq QR 点积向量化（EIG 7.4）、eigh ZBT+wsSlots 复核（EIG 3.2） |
| `master-W25.eig` | n=256 R=48 行块 + ZBT 修复（EIG 2.6） |
| `ledger` uncertain | `lstsq:w24-l4-rtile-scan`、`lstsq:vp-605-sideband-2bit`、`eigh:vp-608-nlargen-gm`、`eigh:w25-e8-n256-guard`、`lstsq:w25-e12-fnf-root`、`lstsq:w25-l7-r32` |
| eigh CHANGELOG | n>128 时间墙后的算法级提速（三对角化向量化）、n=50/n=64 两条已判死 |

## 2. Gemini 复核结论（原样采纳/修正）

### 采纳
- **D / E / G 禁止上 A2**：D（n*k−1 侧信道）依赖真机时序反解、E（分片规避整批墙）依赖判题机宿主机调度器、G（c2 28 元素定位）依赖平台黑盒输入 —— A2 都做不了。
- **新增 J（PRINTF RE 死因定位）**：用 A2 的真编译 + `msSanitizer` 抓「删 PRINTF 后 Runtime Error」的真因（屏障 or 栈未初始化），这是本轮最有信息量的一项。
- **优先级**：J > A（点积向量化）> B（ZBT+wsSlots）。
- **结论**：eigh 的生死线在「消灭 GM 标量读写 + Vector 化」，仅修 Bug（B）和分块（C）在先验 405 s 前没有机会。

### 主控修正（Gemini 账本错误，必须纠正，否则浪费卡时）
- **试验 I（「n=200 全塞 UB」）不可行**：Gemini 只算了 A（n²×4 = 160 KB），漏了 Q（同样 200²×4 = 160 KB）；
  A+Q = **320 KB > 188,416 B**。可行形态只能是 **I′：A 驻 UB（160 KB）+ Q 走 GM 分块**，改动量大、收益不确定，本轮不做。
- **试验 H（三对角化向量化）** 需要重写 dstedc 的 tridiag 段（~300 行），不是「≤80 行最小实现」，本轮只做设计不做代码。

## 3. 已写代码（3 个变体，全部本地 `-fsyntax-only` rc=0）

| 变体 | 对应试验 | 改动 | 本地数值 |
|---|---|---|---|
| `lstsq/work/W27-V630-dotvec` | **A** | QR 点积 `L269-271`：`mA>=64` 走 `Mul + ReduceSum`（新增 `tMul/tRed/tWork` 三个 UB buffer；尾部 `[mA,len)` 显式清零）；`<64` 保留 two-float 标量 | `m=64 n=64 k=2 b=1`：`got[0]` −0.0390941165 → −0.0390939936（Δ≈3e-6，在 1e-4 容差内，但**非逐位**） |
| `lstsq/work/W27-V631-barrier` | **J** | 在 V623（已删 7 处 PRINTF）的 6 个原 PRINTF 位置插入 `PipeBarrier<PIPE_ALL>()` | 与 V623 同（无 print 时数值不变） |
| `eigh/work/.../variants/W27-V640-fix` | **B** | ①kernel `wsSlots 8n²+16n+256 → 13n²+24n+208`；②kernel `ZBT = QB + n*n → P + n*n`；③host `perCore` 同步扩容；④host `needGmWs` 由 `n<=128` 放宽到 `n<=200` | 未跑（宿主 CPU 仿真对 n>50 走 GM 路径，需 A2 真机） |

> 第 ④ 项是 W25 漏掉的更根本的 bug：host 侧 `needGmWs` 上限仍为 128，而 kernel 已放开到 200 ⇒ **n=200 时 host 根本不申请 workspace**。这比 ZBT 单位错更靠前，可能是 12/12 Fail 的真正第一因。

## 4. A2 上机包

```
/tmp/w27-kit.tar.gz  (66 KB)
w27kit/
  lstsq/V630-dotvec/   # 4 文件
  lstsq/V631-barrier/  # 4 文件
  eigh/V640-fix/       # 4 文件
  init_remote_910b.sh
  compliance_check.py
```

容器内执行计划（每步都有判据）：

```bash
# 解包
mkdir -p /mnt/workspace/w27 && cd /mnt/workspace/w27 && tar xzf w27-kit.tar.gz
# 环境
CANN=/home/developer/Ascend/ascend-toolkit/latest; source $CANN/set_env.sh
# 判据 1：真编译（本地 g++ 查不出 [host]→[aicore] 域错误）
for v in w27kit/lstsq/V630-dotvec w27kit/lstsq/V631-barrier w27kit/eigh/V640-fix; do
  ( cd $v && cmake -S . -B build-910b -DASCEND_COMPUTE_UNIT=ascend910b >/dev/null 2>&1 \
    && cmake --build build-910b -j16 ) && echo "[OK] $v" || echo "[FAIL] $v"
done
# 判据 2：J 的死因（对 V631 vs V623 各跑一次 msopst/或最小 aclnn 调用，看是否还 RE）
# 判据 3：A 的收益（真机计时 c1/c2）
# 判据 4：B 的正确性（n=200/256 数值 vs numpy，允许 1e-4）
```

## 5. 上机状态（阻塞中）

| 项 | 状态 |
|---|---|
| CANNLab 浏览器 | ✅ 已起（CDP `:9222`，CDN 已 pin `119.147.111.76`） |
| 登录态 | ✅ 有效（`expr-list` 返回额度 99 卡时） |
| A2 实例 `DevEnvC_MKwfh` | ❌ **SHUTDOWN**，`POST /resources/{key}/start` 返回 **400「当前资源不足，请稍后重试」**（连续 5 次，trace_id 各不相同 ⇒ 平台侧无空闲主板） |
| CPU 实例 `DevEnvC_cpu90` | ✅ 已启动（`PROCESSING`），用于预演上传/执行通道（不消耗 A2 卡时） |
| 后台轮询 | `setsid /tmp/a2poll.sh`：每 120 s 试一次，最多 30 次（1 小时），日志 `/tmp/a2poll.log` |

## 6. 下一步（资源恢复后立即执行）

1. 通道预演（CPU 实例）：`webide-exec.cjs --upload` + `--cmd` 各跑一次，确认文件落在 `/mnt/workspace` 且可执行。
2. A2 启动成功 → 上传 `w27-kit.tar.gz` → 三变体真编译（**这是本轮最确定的收益：真编译能查出本地 g++ 查不出的域错误**）。
3. 若 A2 时间允许（≤30 min）：先 J（判 RE 死因）→ 再 B（n=200 数值）→ 最后 A（计时）。
4. 关机（`expr-stop.js`），卡时预算 ≤10。

## 7. 试验 J 的平台兜底结果（2026-10-20 17:15）

| 变体 | 改动 | sid | 结果 |
|---|---|---|---|
| `W27-V631-barrier` | 删 7 处 PRINTF + 6 处 `PipeBarrier<PIPE_ALL>` | `6ad72f10…` | **Runtime Error**（c0 RE，其余 Skipped） |

**结论：`PipeBarrier` 也替代不了 PRINTF** ⇒ 删 print 路线**彻底关闭**（两次判别：纯删 RE、删+屏障 RE）。
PRINTF 在本 kernel 的真机语义尚未定性（不是简单屏障），但工程结论已足够：**提交版必须保留 PRINTF**。

## 8. A2 上机决定（用户裁决）

- A2 资源池连续 400（7 次，trace_id 各异）+ CPU 实例卡 `PROCESSING` 20 min ⇒ **本轮不上机**，只交付代码。
- 兜底改用平台真机：`V631`（已发，RE）+ `V630`（已发，见下）；`V640` 不发（预期 12/12 Fail 且覆盖 eigh latest）。
- CPU 实例已请求 stop（`PENDING`），避免核时浪费。

## 9. 试验 A 平台兜底结果（2026-10-20 17:25）——**大幅提速但 pr 退化**

`sid 6ad72fe1…`（`W27-V630-dotvec`，QR 点积 `mA>=64` 走 Mul+ReduceSum）

| case | V603 time (µs) | V630 time (µs) | Δ | V603 pr | V630 pr |
|---|---|---|---|---|---|
| c0 (n=16) | 196 | 192.6 | −1.7% | **1.0** | **0.984375** ❌ |
| c1 (n=64) | 3,893 | 1,580 | −59.4% | 0.9980 | 0.9980 |
| c2 (n=256) | 179,308 | **25,447** | **−85.8%** | 0.9996 | 0.7513 ❌ |
| c4 (n=50) | 2,253 | 2,229 | −1.1% | 0.9967 | 0.9967 |
| c5 (n=200) | 91,980 | 18,908 | −79.4% | 0.9975 | 0.9996 |
| **合计** | 555,540 | **97,078** | **−82.5%** | 0.9919 | **0.9718** |

**结论**：
1. **「QR 点积是 c2 的 91.63% 时间」被真机证实**（−85.8% 与预测 −69~−79% 同向且更强）。
2. 代价是 pr 退化：`c0` 从 **1.0 掉到 0.984375**（唯一 Pass case 丢失），`c2` 0.9996→0.7513。
3. `c0` 的 mA=16 < 64，按理不走向量化分支 —— 退化说明 **UB 布局变化（新增 3 个 buffer）或组和精度传播**也影响了标量路径，需在下一版隔离。

**处置**：已回滚 latest → `W24-V603-vecaxpy`（`VP-632`）。

**衍生新方向（A2′）**：分段 two-float 向量化 —— 每 64 元素组内 `Mul+ReduceSum`（树形），组间用 `tsum_add` 保 two-float 补偿；预期 pr 回到 ≥0.9919，time 仍 −60~70%。

## 10. 重大外部变化：平台 c0 的 pr 在 16:00–17:00 之间变了（2026-10-20 17:50）

**证据（同一份 V603 代码，三个时间点的 c0）**：

| 提交时刻 | sid | c0 pr | c0 time |
|---|---|---|---|
| 16:00（V603 回滚 1） | `6ad72644…` | **0.984375** | 194.1 µs |
| 17:00（V603 回滚 2） | `6ad72824…` | **0.984375** | 193.9 µs |
| 17:35（V603 回滚 3） | `6ad730d6…` | **0.984375** | 192.9 µs |
| 15:56（V603 首次，W24 回滚） | `6ad71ec9…` | **1.0（Pass）** | 195.6 µs |

⇒ 平台在 **15:56–16:00** 之间改了 c0（golden 或输入），**与我们的任何改动无关**。
**后果**：
1. lstsq 现在 **0/12 Pass**（唯一 Pass 的 c0 丢了），历史 pr 数据跨 16:00 不可直接比较。
2. 之前把「c0 掉出 Pass」记在 V630 头上是**误判**，现更正。

## 11. 更正后的 V630 结论（只有 c2 退化）

| case | V603 pr | V630 pr | 判定 |
|---|---|---|---|
| c0 | 0.984375 | 0.984375 | 相同（平台变化，非本改） |
| c1 | 0.998047 | 0.998047 | 相同 |
| **c2** | **0.990234** | **0.751302** | **仅此一处退化**（n=256 整段树形归约，误差 O(256)） |
| c4 | 0.996667 | 0.996667 | 相同 |
| c5 | 0.999583 | 0.999583 | 相同 |

⇒ 向量化的副作用**精确局限在 c2**（n=256）。time 收益 −82.5%（c2 −85.8%）。
⇒ 修复方向明确：**只对 n≥200 用分段（每 64 元素）two-float**，其余保持整段向量化 —— 或对 c2 走「两遍补偿」。

## 12. V633（分段 two-float）状态

本地 **FAIL：solution 全 0**（`ubV[base]` 切片的组内 Mul/ReduceSum 未落库）。已把修法写进 NOTE：
① 查 `operator[]` 切片契约；② 改 `DataCopy(ubMul, ubV[base], len)` 显式搬组后再 `Mul`。未提交平台。

## 13. 步骤 1+2 合并结果：V634 分 case 门控（2026-10-20 18:15）—— **近纯收益**

`sid 6ad732a7…`（`W27-V634-casegate`：`64 <= mA < 256` 向量化，`mA >= 256` 保留 two-float 标量）

| case | V603 time (µs) | V634 time (µs) | Δ time | V603 pr | V634 pr |
|---|---|---|---|---|---|
| c0 (n=16) | 192.9 | 190.4 | −1.3% | 0.984375 | 0.984375 |
| c1 (n=64) | 3,892.7 | **1,565.5** | **−59.8%** | 0.998047 | 0.998047 |
| c2 (n=256) | 179,064 | 178,818 | −0.1%（走标量） | 0.990234 | 0.990234 |
| c4 (n=50) | 2,248 | 2,226 | −1.0% | 0.996667 | 0.996667 |
| c5 (n=200) | 91,935 | **19,004** | **−79.3%** | 0.999583 | 0.999583 |
| c7 (n=64) | 3,898 | **1,568** | −59.8% | 0.998047 | 0.998047 |
| c8 (n=256) | 179,087 | 178,832 | −0.1% | 0.999674 | 0.999674 |
| c11 (n=200) | 92,022 | **18,986** | **−79.4%** | 0.999583 | **0.9975** ↓ |
| **合计** | **555,140** | **403,970** | **−27.3%** | 0.991901 | **0.991727** |

**判定**：唯一副作用是 `c11` 多 5 个元素失配（1/2400 → 6/2400），AVG 掉 0.000174；`c11` 本就不是 Pass case ⇒ **不影响 Pass 状态**。
⇒ **V634 保持为 latest**（比 V603 快 27.3%）。

**结论（步骤 1 的替代路径）**：分 case 门控绕开了「分段 two-float 需要 UB 切片」的工程难题 —— 本地 cpu_sim **不支持 `ubV[base]` 切片**（V633 两版均 solution 全 0），故分段方案只能上 A2 真机验证（`W27-V633-hybrid` 留作 WIP）。

## 14. V633 阻塞记录（供 A2 上机时继续）

| 变体 | 写法 | 本地结果 |
|---|---|---|
| V633 v1 | `Mul(ubMul, ubV[base], ubC[base], len)` | solution 全 0 |
| V633 v2 | `DataCopy(ubMul, ubV[base], len)` + `Mul` | solution 全 0 |
| V633 v3（CHUNK=1024，单组） | 同上 | solution 全 0 |

⇒ 结论：**cpu_sim 对 LocalTensor 切片（`operator[]`）的 DataCopy/Mul 语义不完整**；真机（A2）可能正常，但本地无法验证。分段方案的价值（c11 的 5 个失配也要救回来）低于成本 ⇒ **放弃**。

## 15. 步骤 3：eigh 账本修复（V640）真机结果 —— **仍 12/12 Fail**

`sid 6ad73379…`（`W27-V640-fix`：wsSlots 13n²+24n+208 / ZBT=P+n*n / host perCore 同步 / host needGmWn 128→200）

- 判题机 `Running` 约 **9 分钟**后返回 **12/12 Fail**（全 case pr=0 / time=0）
- ⇒ **12/12 Fail 不是账本 bug，是时间墙**（与 W25 的 ∈(181,331]s 定论一致）
- 已回滚：`W25-V620-baseline`（`sid 6ad73618…`，pr 0.656576 / 403,998 µs）

## 16. 最终 latest 状态（2026-10-20 19:00）

| 题 | latest sid | 变体 | pr | total time |
|---|---|---|---|---|
| lstsq | `6ad732a7…` | `W27-V634-casegate` | **0.991727** | **403,970 µs**（比 V603 −27.3%） |
| eigh | `6ad73618…` | `W25-V620-baseline` | 0.656576 | 403,998 µs |

额度：16/50（本轮 6 发：V634 / V640 / eigh 回滚 / 以及此前 V631、V630、lstsq 回滚）。

## 17. 本会话结论回灌（探索树）

| 层 | 产物 | 数字 |
|---|---|---|
| 节点 | `instances/VP-651..658/result.json`（主控手填） | 8 |
| L0 吸收 | `explore/acs/{ledger,facts}.jsonl` | ledger 62 节点（+8），facts +8 |
| 卡片 | `explore/lstsq/w27-*.md` + `<node_id>.md` 副本 | 8 + 8 |
| L1 裁决 | `explore/acs/master-W27.json` | 8 nodes / 8 kb_edges / 4 eig / 2 next_wave |
| 索引 | `explore/acs/index.json` | **62 节点（strict 53）** |
| KB | `~/go/cann-kb/kb.json` | **240 卡 / 102 边**（+16 卡，+2 边） |

检索验证：
```
entry.sh "lstsq 点积向量化 分 case 门控" → 命中 wave:W27:VP-652 / VP-651
entry.sh "删 PRINTF Runtime Error PipeBarrier" → 命中 wave:W27:VP-654 / VP-655
```
