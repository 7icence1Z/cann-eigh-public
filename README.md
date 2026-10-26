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
docs/
  W231-现状总览与路线判决-20261025.md   # ★ 唯一权威现状，先看这个
  README-索引.md                        # ★ 文档该信哪份（有效/作废/历史三分类）
  W230-靶子A不可达的证明…               #   历史结论，已由W279 tc2/8通过更新
  W2xx / W19x / W16x / W11x ...          # 判分情报与实验报告（按波次）
  题目原文-eigh-实对称特征分解.md        # 判分判据的原始出处
eigh/                    # eigh 算子工程：variants/（全部变体）/ best-submit-*/ / attempts/ / CHANGELOG.md
lstsq/                   # lstsq 算子工程：best-submit-1of12 / work/ / trial-ledger.jsonl
cannlab-真机/            # CANNLab 上机实况、两组并行与接替方案、交接
op_host/ op_kernel/      # 仓库根的历史模板；当前提交取 eigh/best-submit-11of12/
关机快照-20261019.md     # W15 收工时的完整状态（额度/账号/坑位）
```

## 当前状态（2026-10-26 · 平台11/12）

**当前最优：W310，平台11/12。** tc9首次通过；仅tc3 Wrong Answer 0.10%/523ms，其余11点Pass。当前工程为`eigh/best-submit-11of12/`；W295保留在`eigh/best-submit-10of12/`作回退。先实现12/12，再完成每个测试点低于100ms；agent不自动提交平台。

- 当前工程：[best-submit-11of12](eigh/best-submit-11of12/NOTE.md)，7/7文件与W310 ZIP一致。
- 平台逐点表与实现：[W310完整记录](docs/W310-平台11of12与边界行精度修复-20261026.md)；[文档索引](docs/README-索引.md)。
- W310相对W295：tc3错误3.03%→0.10%，tc9 3.12%→Pass；原10个通过点保持，无RE/Skipped。
- 关键修复：子合并首末边界行保留TwoFloat，其余行仍f32向量化；不改tol、DELTA符号或列相位规则。
- 当前实验从W310继续，W295留作回退；QL重放的历史快速路径与平台符号不匹配，不能凭自建样例通过恢复为提交方案。
- tc3残留与一列反号量级吻合，但尚无平台输入/golden；先完成12/12，再压低所有点至100ms内。当前无独立真机，不启动环境、不自动提交。

## 快速开始

```bash
# 1) 先看当前状态与结论（唯一权威）
sed -n 1,80p docs/W231-现状总览与路线判决-20261025.md
# 2) 文档太多，不知道信哪份 → 索引
sed -n 1,60p docs/README-索引.md
# 3) 看夜间自动化怎么跑
sed -n 1,120p workflows/verimode3/README.md
# 4) 看探索树与主控层
sed -n 1,80p workflows/explore-tree/DESIGN-explore-graph-20261019.md
# 5) 看 Gemini-4 工作流
sed -n 1,80p workflows/gemini4-real-machine/工作流钩子.md
```

## 本地验证（PC-only，无真机额度时）

真机额度耗尽后，全部排查在 hostsim 上完成：
`tools/hostsim/run.py:build_and_run(variant, n, batch, uplo, mode, seed, out, blocks=40)`。
判据必须用平台口径：λ `atol=rtol=1e-4`、正交 `‖QᵀQ−I‖_F ≤ 1e-4`、
重建 `≤ 1e-4‖A‖_F`，**V 必须逐元素、带符号比较**。

> ⛔ **旧版这里写的是「V 按列符号宽容比较（平台会归一化列符号）」—— 那是错的。**
> 平台逐元素比较、**不**归一化列符号：整列反号 = 整列全错（`w223-signneg` 实测 tc2 6.64%…
> tc2/tc8 的失败形态就是整列反号）。用宽容比较的本地套件会把 tc2/tc8 判成 Pass
> —— 这正是「本地 10/12、平台 8/12」的成因（W231 §九 规矩 2）。

**另注**：`presubmit.py` 自带的官方 12-case 套件里，tc2/tc8 用的是良态随机矩阵
（`n50who.py`/`sweep64b.py` 之外的族），所以它也会把 tc2/tc8 判成 Pass；
真机失分只能靠病态族（`rowscale4` 跨度 1e-4..1e4、`circulant`）在本地逼出来。

三条来自踩坑的经验：
- `blocks` 设 1 和 40 输出**逐位相同**（hostsim 的跨核并行路径不生效）⇒
  「真机多核才会犯的错」本地测不出来。
- 本地 UB/GM 默认零填充、真机是垃圾内存；排查时可置 `EIGH_UB_POISON=nan|big`
  给 UB 与 workspace 投毒，用于检测「读未初始化内存」。
- 测精度不要只用随机矩阵：**良态矩阵一律 0 错**。必须覆盖
  `A = D·S·D`（宽动态范围/加权拉普拉斯）、成对退化谱、未选中三角注入 1e30。

## 纪律（来自实测）

1. 实例（10agent）**只写本地**（sink=jsonl）；`sink=platform` 才允许真机提交。
2. 提交串行：`submit/worker.py` 是唯一写者（flock + 间隔 + 幂等）。
3. 敏感零明文：key 只放 `gate/.env`（600，**不入库**）；`channels.yaml` 只用 `env:` 引用。
4. 每轮必须留：台账（trial-ledger）+ 探索树事实链（facts）+ 结果报告。
5. **平台按 latest 计榜**：任何未验证的改动一旦提交，就会覆盖线上当前成绩。

## 内容边界

- **不含**：API key、cookie、账号口令、代理配置、平台凭据、运行期 state/logs/instances。
- **含**：编排代码、探索树数据（公开 submission id）、判分情报（公开 ranking 反推）、实验结论。

## 协作

- 分支：`main` 为稳定；改动走 `feat/<topic>` + PR。
- 提交前自查：`grep -rE 'sk-[A-Za-z0-9]{16,}|ghp_|cannjudge_auth' . --exclude=README.md` 必须为空
  （不加 `--exclude` 会命中本行说明自身，属正常）。
- 提交面体检（仓库外工具）：`python ..\tools\static_check.py --dir <版本目录>`
  （查 UB 预算 / 保护 return / 平台高危词 / 四件 md5；有阻断项就别提交）。
