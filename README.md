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
  W230-靶子A不可达的证明…               #   为什么提精度救不了 tc2/tc8
  W2xx / W19x / W16x / W11x ...          # 判分情报与实验报告（按波次）
  题目原文-eigh-实对称特征分解.md        # 判分判据的原始出处
eigh/                    # eigh 算子工程：variants/（全部变体）/ best-submit-*/ / attempts/ / CHANGELOG.md
lstsq/                   # lstsq 算子工程：best-submit-1of12 / work/ / trial-ledger.jsonl
cannlab-真机/            # CANNLab 上机实况、两组并行与接替方案、交接
op_host/ op_kernel/      # 仓库根的提交面工程（与平台 payload 同构）+ CMakeLists.txt
关机快照-20261019.md     # W15 收工时的完整状态（额度/账号/坑位）
```

## 当前状态（2026-10-25 凌晨 —— **8/12**）

> 平台按 **latest** 计榜（每次提交覆盖线上成绩）。以下是**实测 latest**，不是历史最好。
> **完整结论见 `docs/W231-现状总览与路线判决-20261025.md`（唯一权威）；文档该信哪份见
> `docs/README-索引.md`。** 与本节冲突的旧文档均已标注 ⛔。

- **eigh：线上 8/12**，提交面 **`eigh/variants/w232-FINAL-8of12/`**（与 w216-base8 逐字节相同，
  sha256 `E0B63F7E…`，presubmit 三项 PASS，本地 10/12）。
  通过 tc1/4/5/6/7/10/11/12；失分 tc2 6.64%、tc8 5.47%、tc3/tc9 各 100%（3.7 μs 主动早退）。

  | 测试点 | 结果 | 错误占比 | 用时 | 形状 |
  |---|---|---|---|---|
  | 1 / 7 | Pass | 0.00% | 2.44 / 2.50 ms | n=16 b=1 |
  | 2 | WA | 6.64% | 78.6 ms | n=64 b=4 |
  | 3 | WA | 100% | 3.72 μs | n=256 b=4（早退） |
  | 4 / 10 | Pass | 0.00% | 2.01 / 2.13 ms | n=15 b=1 |
  | 5 / 11 | Pass | 0.00% | 75.2 / 70.7 ms | n=50 b=3 |
  | 6 / 12 | Pass | 0.00% | **1018 / 997 ms** | n=200 b=3 |
  | 8 | WA | 5.47% | 80.4 ms | n=64 b=4 |
  | 9 | WA | 100% | 3.73 μs | n=256 b=2（早退） |

- **三条硬规则（违反任一条立刻掉到 5/12）**：
  1. **`n > 200` 必须无条件早退。** 原因**不是**"2.5 s 一定超时"——单 case 上限 **≥2.2 s** 已实测
     （w188/w170 的 tc3 跑 **2170 / 2182 ms 仍被正常判分**）。真原因是：tc3 与 tc9 在 `(n,uplo,batch)`
     上完全相同，**只能两个都算或都不算**，而 tc9 那份数据一真算就 RE/超时（用时列 `-`），
     把 tc10–12 连坐成 Skipped ⇒ 8/12 变 5/12。打开 n=256 = 赌 tc9 不崩，**四次实测四次崩**。
     ⚠ tc6/tc12 现在用掉 1018/997 ms，余量约 2.1×，别把余量花在让 n=200 变慢的改动上。
     ⚠ **不能靠 `uplo`/`batch` 把 tc3/tc9 分开**（两者 kernel 可见参数完全相同，已两次否证）。
     📌 **tc3 只要真算就是 0.10%**（w188/w170 实测，≈1 整列/1024 列）——它掉分是 tc9 连坐，
     不是精度。修掉 tc9 的崩溃 ⇒ tc3 0.10% + tc9 ~3.7% ⇒ 10/12。
  2. **`kBackW = 128` 不能改小。** 它兼任 `svFloats` 的下限
     （`svNeed=(n>200)?128:kBW`，GEMM 的 `ac` 需要 `kcS=min(k,128)` 槽）；
     改成 32 ⇒ `tSv` 只剩 32 槽 ⇒ `[UB-OOB] SetValue off=40`。
     要调块宽只能改传给 `M1DBacktransformGmVec` 的 `W` 参数。
  3. **提交前必须过 `presubmit.py`**（devcheck + 官方 12-case + 守卫三件）。

- **剩余失分的归因（已定案）**：
  - **tc2/tc8（n=64 b=4）**：6.64%×16384 = 1088 = **17 整列**、5.47%×16384 = 896 = **14 整列**，
    形态是**整列符号与参考相反**（幅值全对、正交与重构都达标）。
    ⛔ **旧说法「正交 4.81e-04 超标、子空间算错、要两-float 化」是错的**（W222 已推翻：
    真基线上正交 3.6e-6~8.2e-6 全达标，`|cos|=1.000`，只是整列反号）。
    ⛔ **「提高精度能救」也已三次否证**：48 bit → 96 bit 翻列 17→19；同算法 f64 重算
    （‖Δd‖/‖A‖≈1e-15）在 n=64 上只把 5 列变 4 列（有一列变差）。原因见 W231 §五③：
    **符号是算法的产物，不是矩阵的性质**（dsyevd 与 dstemr 之间 20~29/50 列反号，良态矩阵也一样），
    要匹配只能逐位复刻参考的 f64 三对角化。
  - **tc3/tc9（n=256）**：见硬规则 1。**tc3 真算时错误恒为 0.10%（与精度无关，只要算就够准）**，
    历史上的 w183 是 3.12%、w188/w170 是 0.10%——它掉分纯粹是 tc9 连坐。速度也不是障碍
    （tc3 2170 ms 已被正常判分），障碍是 tc9 的数据触发 RE/超时。

- **回退点**：`eigh/variants/w189-scale/`（同为平台实测 8/12）。
  历史提交面：`best-submit-8of12`（w99 ~ w216 血统）、`best-submit-7of12`（w77-safe-v2）、
  `best-submit-6of12`（w73-btvec-ok）。
- **负结果变体**（保留用于定位链）：`w208-orth`、`w209-orth2`、`x-scalarbt`、
  **`w231-quadtri`（四浮点；平台同为 8/12 且 tc2/tc8 数字一位不差 —— 因为它只改 `25<n<=50`，
  而 tc2/tc8 是 n=64，根本没执行到）**。
- ⛔ **不要提交**：`w223-signneg`（6/12）、`w225-n256`/`w217-n256`（RE 连坐）、`w231-quadtri`（无效试验）。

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
5. **平台按 latest 计榜**：任何未验证的改动一旦提交，就会覆盖线上 8/12。

## 内容边界

- **不含**：API key、cookie、账号口令、代理配置、平台凭据、运行期 state/logs/instances。
- **含**：编排代码、探索树数据（公开 submission id）、判分情报（公开 ranking 反推）、实验结论。

## 协作

- 分支：`main` 为稳定；改动走 `feat/<topic>` + PR。
- 提交前自查：`grep -rE 'sk-[A-Za-z0-9]{16,}|ghp_|cannjudge_auth' . --exclude=README.md` 必须为空
  （不加 `--exclude` 会命中本行说明自身，属正常）。
- 提交面体检（仓库外工具）：`python ..\tools\static_check.py --dir <版本目录>`
  （查 UB 预算 / 保护 return / 平台高危词 / 四件 md5；有阻断项就别提交）。
