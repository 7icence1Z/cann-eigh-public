# cann-eigh · 团队工作流与算子工程

> private 团队仓库。三块内容：**夜间 10agent 标准模式三（含探索树 + 主控层）**、**Gemini-4 真机工作流**、**eigh/lstsq 工程与判分情报**。

## 目录

```
workflows/
  verimode3/             # 夜间自动化 10agent 标准模式三（最新版）
    README.md            # 设计/纪律/运维
    INDEX-10AGENT.md     # 波次索引与历史结果
    orchestrator/        # graph.py（wave 状态机）、dispatch_m3.sh（实例派发）
    tools/               # launch_wave / absorb_wave(L0) / master_wave(L1) / build_variant / res_gate ...
    prompts/master-wave.md
    registry/verification-points.yaml
    config/verimode3.env # 参数（无密钥）
    gate/channels.yaml   # 通道池（key 一律 env: 引用，明文在本地 gate/.env，未入库）
  explore-tree/          # 探索树 P0（节点/事实/矩阵/缺口）
    DESIGN-explore-graph-20261019.md
    tools/explore_view.py
    acs/{SNAPSHOT,facts,ledger,index,master-W19}.jsonl|json
    lstsq/*.md           # 23 张探索卡
  gemini4-real-machine/  # Gemini-4 参与的拆分/批评 + 真机提交闭环
    工作流钩子.md
    10agent-并行工作流-INDEX.md
docs/                    # 判分情报与实验报告（W20/W21/十题目标/外部账号经验）
eigh/                    # eigh 算子工程：best-submit-8of12 / best-submit-7of12(回退) / best-submit-6of12(回退) / attempts/ / variants/ / CHANGELOG.md
lstsq/                   # lstsq 算子工程：best-submit-1of12 / work/ / trial-ledger.jsonl
cannlab-真机/            # CANNLab 上机实况、两组并行与接替方案、交接
op_host/ op_kernel/      # 仓库根的提交面工程（与平台 payload 同构）+ CMakeLists.txt
关机快照-20261019.md     # W15 收工时的完整状态（额度/账号/坑位）
```

## 当前状态（2026-10-22 22:5x 更新 —— **8/12**）

> 平台按 **latest** 计榜（每次提交覆盖线上成绩）。以下为**实测 latest**，不是历史最好。

- **eigh**：线上 **8/12 Pass**，提交面 `eigh/best-submit-8of12` = `w99-zbzero100`（已实测）。
  总用时 **2326 ms**，pr 分布 `1 / .9336 / 0 / 1 / 1 / 1 / 1 / .9453 / 0 / 1 / 1 / 1`（均分 **82.32%**）。
  - 相对 7/12 的净增量：**tc12 2.01% → 0.00% Pass（996 ms）**，并把 tc6 从"逐次漂移"
    （一次 Pass、一次 WA 1.48%）变成**稳定 Pass（1016 ms）**。
  - 根因（本轮新发现）：dstedc 合并读了 **workspace 里从没被写过的 ZB 后半段**
    （slots `[n²+n²/2, 2n²)`）。真机 workspace 是复用内存 ⇒ 同一份二进制逐次结果不同；
    本地 hostsim 恒为零 ⇒ 永远看不见。修法 = GM 路径里 `n > 100` 时把 ZB 清零（≈5 ms）。
    详见 `eigh/variants/w99-zbzero100/NOTE.md`、`docs/W97-W98-n256墙量化与未初始化workspace-20261022.md`。
  - 回退点：**7/12** = `eigh/best-submit-7of12`（`w77-safe-v2`，总用时 2383 ms）；6/12 = `w73-btvec-ok`。
  - **per-case 墙实测 < 1958 ms**：1714 ms 能跑、1958 ms 实测 Runtime Error（`candidate-w76`）。**任何 case 目标用时必须 <= 1.7 s。**
  - 更正：73.32% 是 2026-10-14 的 A2 版（`eigh/versions/vA2-submitted-20261014`），不是当前。
- **lstsq**：线上 **8×total−1 + c2 差 28 元素**，pr 均分 **0.9919**（latest `6ad71ec9…`，V603/Axpy，555,533 µs）；
  平台 score 需 12/12 Pass 才非 0，故当前 0 分。
- **eigh 0 分 case 的现状（2026-10-22 22:5x 更新）**：只剩 **tc3/tc9（n=256）**，且不是超墙、是
  **守卫主动返回**（`n>200` ⇒ 3.7 us 返回 ⇒ 100% 错）。真机 per-case 墙实测落在 **(1714, 1958] ms**。
  - n=256 为什么进不去（本轮量化）：**单矩阵真机 1171 ms**（`if (n>200 && b!=0) continue` 探针实测），
    平台按**顺序**跑 batch ⇒ 满批 4 个 ≈ **4.7 s ≫ 墙** ⇒ 必然 Runtime Error。
    要过墙需**单矩阵 ≤ ~490 ms ⇒ 2.4× 单核提速**，是重写级（三对角 matvec 是 O(n³) 标量、占 58%）。
- **eigh 最新动作**：`docs/W97-W98-n256墙量化与未初始化workspace-20261022.md`
  （n=256 单矩阵 1171 ms 的墙量化 + 找到并修掉「读未初始化 ZB」⇒ 8/12）。
- **eigh 剩余失分归因（已用实验定论）**：
  - tc3/tc9（n=256）：见上，需 2.4× 单核提速。
  - tc2/tc8（n=64，6.64% / 5.47%）：本地 4 类数据族（随机/聚集/病态/**严格二重退化**）× uplo 0-1
    × blocks 1-40、以及 **workspace 投毒**（nan/1e30/随机）全部 pr=1.0000 零翻列，**无法复现平台的翻列**；
    λrel 5e-8 只是 f32 输出的量化底、非算法误差。它是独立于 ZB 缺陷的确定性数值缺陷（n=64 对投毒免疫）。
    详见 `docs/W51-...-20261022.md` §4 与 `docs/W97-W98-...-20261022.md`。

## 快速开始

```bash
# 1) 看夜间自动化怎么跑
sed -n 1,120p workflows/verimode3/README.md
# 2) 看探索树与主控层
sed -n 1,80p workflows/explore-tree/DESIGN-explore-graph-20261019.md
# 3) 看 Gemini-4 工作流
sed -n 1,80p workflows/gemini4-real-machine/工作流钩子.md
```

## 纪律（来自实测）

1. 实例（10agent）**只写本地**（sink=jsonl）；`sink=platform` 才允许真机提交。
2. 提交串行：`submit/worker.py` 是唯一写者（flock + 间隔 + 幂等）。
3. 敏感零明文：key 只放 `gate/.env`（600，**不入库**）；`channels.yaml` 只用 `env:` 引用。
4. 每轮必须留：台账（trial-ledger）+ 探索树事实链（facts）+ 结果报告。

## 内容边界

- **不含**：API key、cookie、账号口令、代理配置、平台凭据、运行期 state/logs/instances。
- **含**：编排代码、探索树数据（公开 submission id）、判分情报（公开 ranking 反推）、实验结论。

## 协作

- 分支：`main` 为稳定；改动走 `feat/<topic>` + PR。
- 提交前自查：`grep -rE 'sk-[A-Za-z0-9]{16,}|ghp_|cannjudge_auth' . --exclude=README.md` 必须为空
  （不加 `--exclude` 会命中本行说明自身，属正常）。
- 提交面体检（仓库外工具）：`python ..\tools\static_check.py --dir <版本目录>`
  （查 UB 预算 / 保护 return / 平台高危词 / 四件 md5；有阻断项就别提交）。
