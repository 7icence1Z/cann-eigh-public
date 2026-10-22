# 真机计划修订集 v2（P3 裁决产物 · 2026-10-17）

> 基线：`REAL-MACHINE-PLAN-20261017.md`（v1）。本文件只写**变更**，未提及处沿用 v1。
> 每条变更标注来源：`[DP]`=deepseek-v4-pro 正确性 · `[PF]`=deepseek-v4.1-flash 性能 · `[GLM]`=glm-4-flash 工程 · `[RSK]`=deepseek-v4-flash 对抗 · `[实测]`=本轮新增实测。

---

## R0. 结论先说：v1 的一个核心前提被推翻

**题面原文**（`TASK-BRIEF.md:29-31`，与 `docs/题目契约-公开API实测.md:47` 互证）：

> 特征向量**不逐元素比较**（有整列变号自由度），改为：正交性 `‖QᵀQ−I‖_F ≤ 1e-4`；重构误差 `‖A_eff − Q·diag(λ)·Qᵀ‖_F ≤ 1e-4·‖A_eff‖_F`

`[实测]` 用 baseline kernel 的输出（`/tmp/exp-sig/out_n64_pairs.txt`）按该判据复算：

| 判据 | 实测 | 阈值 | 结论 |
|---|---|---|---|
| 特征值 max_rel | 5.656e-08 | 1e-4 | PASS |
| 正交性 `‖QᵀQ−I‖_F` | **2.925e-07** | 1e-4 | PASS（余量 340×） |
| 重构 `‖R‖_F/‖A‖_F` | **5.302e-08** | 1e-4 | PASS（余量 1900×） |
| 旧 `check_sim.py` 的 V 逐元素比 | 0.891 | — | **平台不采用** |

**⇒ 三条后果**
1. **v1 §1.3(b)「简并子空间旋转」是伪问题**：平台口径下 `QΛQᵀ` 对子空间内任意正交旋转不变，该项**不可能扣分**。
2. `check_sim.py` 的 `pr_V` **不是平台口径**，不能再用它指导攻关（保留仅作调试探针）。
3. **平台 n=64 的 0.9336 必然出在别处**（tiling / 边界 / batch / UPLO / 平台真实 shape），而不是"特征向量错"。

**新增本地检查器**（已落地，不占真机）：
`/tmp/exp-sig/check_platform.py` —— 严格按题面复算正交性/重构/特征值，并同时给出 3 个候选 pr 口径。

---

## R1. 计划结构变更

| 变更 | 内容 | 来源 |
|---|---|---|
| **删除** v1 §2-C2（简并结构验证） | 平台不看 V 逐元素，该项无论证价值 | `[实测]`+`[DP]` |
| **新增 P0-0.5（本地，上机前）** | 用平台 API `download` 取 testcase 输入（`docs/题目契约-公开API实测.md:43` 明确 `testcases[]` 不含 shape），再用 `check_platform.py` 复算 → **本地定位 0.9336 的真因**，不必烧卡时 | `[实测]`+`[RSK]` |
| **C1 改写** | 由"是否 <180s"改为**两段判定**：先判`是否正常退出/是否产出结果/device error code`（证伪"崩溃"），再判耗时 | `[PF]` P0 |
| **新增 A7** | 真机复现平台杀点：`find <output> -maxdepth 2 -name '0'`、`ls <output>/profiler*` —— 平台杀点报的是 `profiler 输出路径缺失`，可能是**路径约定**而非超时 | `[RSK]` P1-3 |
| **A1 降级** | 真编译"0 error"是**不耗提交额度**的独立信息，仍值得做；但它**不能**替代 A2/A6 | `[DP]` P1 |
| **B2 缩表** | 真机只跑 `n=200×2 / n=224 / n=256×4` 四个大形状；其余形状留本地（7s 级） | `[RSK]` P1-3 |
| **C3/B3 移出本次会话** | 性能变体对比（vbrow 收益、7 variant×12 shape）与"先拿 12/12 入场券"目标冲突，分批开机再做 | `[RSK]` §6.3 |
| **P3 提交整段移出真机会话** | 先 P4 关机，再在本地走提交门禁 —— 提交不需要卡 | `[RSK]` P2-1 |

---

## R2. 提交链路（v1 最大盲区，`[RSK]` P0-1）

现状风险：`submit2.js` 读 `_payload.json`（**静态快照**，baseline 内容），**不读 `src/`**；`submit.js` 对缺失的第 4 个文件 `tiling_key_linalg_eigh.h` 静默 skip ⇒ **payload 混合版本 → 编译错误 → latest 计榜直接覆盖线上 6/12**。

**强制规则（写死，不再讨论）**：
1. **唯一入口** `bash submit_gate.sh --variant <name>`：只从 `submit/code` 读 4 文件、复现 `submit3_direct.js:24` 注入的 tiling_key 前缀、打印 4×sha256 + `needGmWs` 行、要求人工回填 variant 名后才发。
2. **封禁** `submit2.js` / `submit.js` / `tools/cj.sh submit` / `proto/` 路径。
3. 提交后 **3 秒内**必须落 `_probe_<sid>.json`，否则立即 abort 并 `poll_sub.js <sid>`。
4. **每天最多 1 次"能改变分数"的提交**，其余一律 `--dry`。

---

## R3. 计时方法学（`[PF]` P0/P1）

统一口径，否则数据不可比：

```
warmup 3 次 → 独立跑 N=5 → 取 median 与 min
host 侧: aclrtSynchronizeStream 前后 wall-clock
另附一次 msprof/aclprof 的 kernel-only 耗时（并记录 profiler 开启本身的放大倍数）
禁止: 段间插 synchronize 做分段计时（会串行化流水、放大 sync，伪瓶颈）
```
- 分段若必须做 ⇒ 拆独立算子 + 同时记录端到端作校准，并在报告里声明"改变了多核重叠结构"。
- 每轮记录 `npu-smi` 的 **AI Core 频率/温度/功耗**，排除降频漂移。

## R4. 关键判定式改写

| v1 | v2 |
|---|---|
| `n=256 b=4 耗时 <180s?` | `wall_median < 90s`（给装载 + profiler 留 2× 余量）；且 `exit_code==0` 且产出结果文件 |
| `卡时 ≤ 4 卡时` | `会话墙钟 = Σ(STOP_TS−START_TS) ≤ 240 min`（容器内 `date +%s` 生成，两端各留一条 `GET resources` 原始 JSON 旁证）—— 平台**无额度查询端点**，只能用墙钟近似 |
| `关机确认 status=SHUTDOWN` | 循环 `GET` 至 `"status":"SHUTDOWN"`（≤30×10s），末次 JSON 存 `logs/final_state.json` |

---

## R5. 新增 A 类真机项（`[PF]` 补 10 条）

1. HBM/GM 带宽：区分 scalar load 与 burst DMA，判定 memory-bound vs compute-bound
2. DVFS/频率/温度/功耗墙（`npu-smi`）
3. sync 开销：SetFlag/WaitFlag 次数、pipeline 级数
4. UB/L1 真值 + **DoubleBuffer 是否生效**
5. 多核切分：`blockDim/GetBlockNum/GetTaskRation/GetSubBlockNum` + 尾核浪费
6. AIC/AIV 数量与混部（910B3 ratio 1:2，cube 是否闲置）
7. CANN 9.0.0 vs 本地裁剪版的 codegen 差异
8. launch 与 kernel 执行拆分（launch 占比）
9. profiler 单算子开关 + 其开销量化
10. **batch 是真并行还是串行**（决定 n=256 b=4 是否 ≈ 4×b=1，直接影响"墙"的推断）

---

## R6. 会话护栏（`[RSK]` 三条硬红线 + `[PF]` P0）

**硬红线**
1. **不可逆操作零许可**：禁止 `DELETE .../resources/{key}`、禁止换规格/换机（A2 换机=删重建=数据全丢）、禁止对 `submit/ versions/ docs/` 做 `git clean`/`rsync --delete`/`rm -r`；真机开工前后 `md5sum` 快照 diff 必须为空。
2. **禁止任何 >180s 的前台命令**：长任务一律 `nohup bash x.sh > logs/<tag>.log 2>&1 & echo $! > <tag>.pid; date +%s > <tag>.ts`，用 `webide-exec --cmd "tail -5 <tag>.log; ls /tmp/DONE_<tag>"` 轮询。
3. **关机以 GET 到 `SHUTDOWN` 为准**，不以"我点了 stop"为准；离屏前必须 `tail -1 logs/gate.log` 显示 `SHUTDOWN`。

**保活与 checkpoint**
- 单卡空闲 30 分钟会自动关机 ⇒ 每个阶段结束即 checkpoint 落盘；长跑期间容器内挂心跳（周期 `npu-smi`），并明确"心跳是否算活跃"为**未知**，不作为保险。
- 容器内开工先落 `date +%s > logs/START_TS`，挂 65 min 自动收尾 watchdog。

---

## R7. 上机前必须完成（开机前清单，`[GLM]` + `[RSK]`）

- [ ] `P0-0` A2 启动探测（一次；400 则进入降级判定）
- [ ] **降级判定**（10 分钟内）：CPU 实例开机后依次验
      `ls $ASCEND_HOME_PATH/compiler/ccec_compiler/bin`（非空）→ `find $ASCEND_HOME_PATH -name ASCConfig.cmake`（有）→ `npu-smi info`（预期失败属正常）
      任一不满足 ⇒ **判"降级无效"，当天不再试**
- [ ] 上机包与脚本全部就位、幂等、可重跑；上传后三方 md5 比对（本地 variant / 远端文件 / 落盘记录）
- [ ] `submit_gate.sh` 就绪并 dry-run 通过
- [ ] `check_platform.py` 已纳入本地回归（替代 `pr_V` 作为主判据）

---

## R8. 修订后的验收判据（全部可机器判定）

| # | 硬判定 |
|---|---|
| 1 | `set -o pipefail; cmake --build build-910b -j8 > build.log 2>&1; echo RC=$? >> build.log`；`grep -cE '\berror:|Error [0-9]' build.log` == 0 |
| 2 | `results/runs-<UTC>.json` 每项含 `{variant,shape,wall_median_s,kernel_us,exit_code,pr_platform,kernel_md5,cmd}`；`jq 'length'` == 预期数 |
| 3 | `jq '[.[] | select(.wall_median_s < 90 and .exit_code==0)] | length'` == 总项数 |
| 4 | `grep -c SHUTDOWN logs/final_state.json` == 1 |
| 5 | 会话墙钟 `Σ(STOP_TS−START_TS) ≤ 240min` |

---

## R9. 本轮**明确不做**（继续收敛）

- n=64 简并结构验证（伪问题，已删）
- vbrow 收益与 7 variant 性能对比（移出本次会话）
- 在真机上改 `submit/code` 或 `variants/` 下任何文件（扩展到全部文件，md5 快照 diff 检查）
- `upload`/`submit`（P3 移到关机后、本地执行）
- `uplo=1` 的精度判据（但**允许**跑一次仅判"不崩"）
