# lstsq 目标卡（goal-card）· 2026-10-17

## 一、任务

平台：CANNJudge `lstsq`（problem_id `6ab0ff69b0477ec41e3515bc`）
计算：`min_X ||A X - B||_F`，driver 固定 `'gels'`（Householder QR + 三角回代）

| 张量 | shape | dtype |
|---|---|---|
| A | `[..., m, n]`，m≥n，列满秩，cond₂≤1e3 | float32（/bf16 声明） |
| B | `[..., m, k]` | 同上 |
| solution | `[..., n, k]` | 同上 |
| residuals | `[..., k]`（**m>n 才有**；m=n 为空张量） | 同上 |

范围：m∈[1,1024]，n∈[1,min(m,512)]，k∈[1,64]，batch∈[1,32]。
residuals = 每列 `||Ax-b||₂²`（**平方和，不开方**）。

## 二、验收判据（平台逐 testcase）

- `solution` 与 `residuals` 均：`atol≤1e-4` 且 `rtol≤1e-4`
- 12 个 testcase **全 Pass 才有 score**
- 禁止：完整最小二乘实现直接调用、CPU 回退、对残差开方

## 三、目标（分三档）

| 档 | 条件 | 收益（据 2026-10-17 排行榜） |
|---|---|---|
| T1 保底 | 12/12 Pass | 立刻脱离 0 分（同档队伍 7.87~14 分） |
| T2 进前三 | 12/12 + tmax < 2.8ms | 第三名 27.80 分 |
| T3 争第一 | tmax ≈ 480µs | 40.53 分 |

当前：**探针版 0 分**（12 WA）。本轮第一目标 = T1。

## 四、已知 shape 分档（time 标定，非官方）

| 档 | case | work≈m·n·batch | best_time |
|---|---|---|---|
| G1 | tc0/3/6/9 | ~512 | 8.0 µs |
| G2b | tc4/10 | ~8.2k | 23.6 µs |
| G2a | tc1/7 | ~18.8k | 27.2 µs |
| G3b | tc5/11 | ~131k | 238 µs |
| G3a | tc2/8 | ~295k | 316 µs |

⇒ 最大约 (768, 384)，无大 batch 迹象。**k 未单独探测**（实现不依赖）。

## 五、本地已验证（阶段 1）

- `local/py_qr.py` 的 Householder QR 与 numpy 对拍：f64 1e-14、f32 1.7e-5（阈值 1e-4，余量 6×）
- ⇒ 算法与精度模式均已确认，可进入 kernel 实现

## 六、当前实现（v1 标量版）

- Host：解析 m/n/k/batch → tiling；`SetBlockDim(min(batch, cores))`；workspace = (m·n+m·k)·batch·4B + 1KB
- Kernel：`KernelLinalgLstsq<DT_A>`，按 batch 分核；逐列 Householder（A 的右侧列 + B 全列同步 Qᵀ）；上三角回代；m>n 时写 residuals
- 数据通路：workspace GM 标量 GetValue/SetValue（**正确性优先，不做 UB 缓存**）

## 七、性能路线（eigh 负结果已排除的路）

- ✗ UB 常驻缓存 / VB 行 DMA / ZB 列 DMA（eigh 实测负收益）
- ✓ 减少调用次数（算法级重组）：分块 QR（panel + trailing update）、行块 DMA、用向量指令做 rank-1 更新
- 先拿到 12/12，再按平台 time 决定是否值得优化

## 八、纪律

- 单变量：每发只改一处，`decide_next` 的 `falsifies` 为空则不发
- 每发后 `trial_ledger.py append` + `check-termination`
- 提交间隔 ≥70s；真提交前备份变体 + 记回滚 md5

---

## 九、W14 回合目标卡（2026-10-19 · 用户拍板）

**范围**：仅三发诊断实验，不改架构、不做性能优化。
**上游事实**：`notes/W14-P0A.md`（19 发实测 + H1/H2 精确分解 + 6 组同 shape 对照）。
**状态**：12 case 中 1 Pass（c0），T1（12/12）未达。

### 9.1 本轮验收判据（每发必须满足）

| 项 | 判据 |
|---|---|
| 单变量 | 每发相对其对照只改 1 处（H4/H5 对照=`submit/code`；V41 对照=`V40`） |
| falsifies | 已写明（见 9.2），写不出即不发 |
| 本地闸门 | `build_and_check.sh` 两档（b4/b3）rc=0 且 `[result] PASS` |
| 合规 | `compliance_check.py` 规则 1+2 = 0 命中 |
| 提交 | `submit_gate_lstsq.sh --yes` 抓到 `✅ submissionId=`（429 时只认该行） |
| 回填 | `results.jsonl` + `trial-ledger.jsonl` 各 1 行，pr/time 完整 |

### 9.2 三发定义（终版）

| # | 变体 | 改动 | falsifies（若成立） | 若成立则 |
|---|---|---|---|---|
| 1 | `W14-H4-touch` | `ubSol` 全 buffer 标量 `SetValue(i, GetValue(i))`（不改数据） | pr 仍为基线/H 型 0.5 | touch 不是修复源 ⇒ 转"UB 写回可见性"专项 |
| 2 | `W14-H5-nosol` | 跳过 solution 写回 `DataCopyPad`，保留 `S_MTE3`/`MTE3_S` 配对 | 唯一判据 = c0 的 pr：=0 ⇒ 写回生效；仍=1 ⇒ GM 未被覆盖 | 写回非唯一通路 / 判分读的不是该 GM |
| 3 | `W14-V41-b012` | 单核连续跑 b0,b1,b2（对照 V40） | batch4 组 = 0.75 ⇒ 3 次无害、坏点=4；= 0 ⇒ 3 次即坏；= 0.5 ⇒ 第 3 个 batch 写入被吞 |

### 9.3 本轮不做

- 不做性能改动（不减少 DMA 次数、不引向量指令）
- 不改 host 侧（除 H5 的 kernel-only 改动）
- 不引入新的 PRINTF（防"打印数目"混杂变量）
- 不与 W13 的 22 个候选合并提交

### 9.4 终止条件（本轮）

- 三发全部回填完成 → P6 复盘即终止；
- 连续 2 发零信息 → 提前终止并改写方向（H4/H5/V41 中任一零信息不触发，需连续 2 发）；
- 平台 429 → 停止，不再重试。
