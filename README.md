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
  W480-状态总览与变体台账-20261029.md    # ★★ 唯一权威现状（按现状持续更新，读 §零；含变体台账、硬约束、被否证假设）
  W470-提速十倍方案调研.md               # ★ 争第一路线（A 线四段式：WY→Sturm 二分→并行反迭代→V=Q·Y；cube 证据；不值得做的方向）
  W460-目标前三-f32全tile重写方案-20261029.md  # ★ 重写方案 + subagent 上下文耗尽教训（§四之二：T1→T4 分解）
  W430-现状总览-20261028.md             # 历史（12/12 + 8/12<100ms + 性能画像），已被 W480 取代
  W424-新判题机v2与argmax符号口径-20261028.md  # ★ v2 判题机 / 列符号 argmax 口径（提速前提）
  W428-n64向量化三对角与8of12-20261028.md      # 历史：n=64 走向量化 bulk，tc2/8 3.1×（已被 W471 的 ×11 取代）
  README-索引.md                        # ★ 文档该信哪份（有效/作废/历史三分类）
  W231-现状总览与路线判决-20261025.md   # ⛔ 已被 W480 取代（仅存档）
  W415-新评测机故障-证据链-20261028.md  #    故障期证据（评测机已修复，见 W424）
  W2xx / W19x / W16x / W11x ...          # 判分情报与实验报告（按波次）
  题目原文-eigh-实对称特征分解.md        # 判分判据的原始出处
eigh/                    # eigh 算子工程：variants/（全部变体，每个带 NOTE.md + RESULT.md）/ attempts/ / CHANGELOG.md
                         #   当前提交包 = variants/w502-n16mad/（kernel md5 7300af65，v2 判题机 12/12，榜面 31.03）
lstsq/                   # lstsq 算子工程：best-submit-1of12 / work/ / trial-ledger.jsonl
cannlab-真机/            # CANNLab 上机实况、两组并行与接替方案、交接
op_host/ op_kernel/      # 仓库根的历史模板；当前提交取 eigh/variants/w502-n16mad/
关机快照-20261019.md     # W15 收工时的完整状态（额度/账号/坑位）
```

## 当前状态（2026-10-30 · `eigh__v2`：平台 12/12，**榜面 26.68 分，第 4 名**）

**当前最优 → [variants/w502-n16mad](eigh/variants/w502-n16mad/NOTE.md)**
（kernel md5 `7300af656d40cbc129ef400e10a28a5f`，= `eigh/best-submit-12of12-v2/` 四件逐字节一致），
提交 ID **`6ae45e691dac5d235b6e299a`**，12/12 全部 Pass，12 case 合计 **410 894 µs**。

**⚠ 两个读数陷阱，务必分清（2026-10-30 实测）：**
1. **榜面分数只有 `/ranking` 的 `score` 字段是真的 = 26.68。**
   `work\w480\score.py` 用公开 `testcases[].tbest` 复算会**系统性高估约 16%**
   （我们 5 发复算 30.37/30.47/30.39/30.88/31.03，×0.86 才落到榜面量级）。
   **写进文档的"我们现在几分"一律取 `/ranking`；`score.py` 只能叫"估算"。**
2. **`tbest` 是跑步机**：冠军每天压它（今天 n=15 41.80→40.7、n=50 143.47→138.7），
   同一份代码放几天榜面分数会自己衰减。**跨日分数不可比，只比「我们自己的 µs」。**
   例：`6ae44d54` 显示 31.33、`6ae45e69` 显示 31.03，其实我们更快了（同口径 **+0.15**）。

**当前榜单**：#1 只想放假 **82.09** / #2 nglsd **78.88** / #3 **awaw_a 29.41** / **#4 我们 26.68** / #5 16.81。
**❗ 我们已被 `awaw_a` 超过，#3 不再是"锁定"状态**，差 2.73 分。
最权威现状 → [W480-状态总览与变体台账-20261029](docs/W480-状态总览与变体台账-20261029.md) §零；
[文档索引](docs/README-索引.md)。

- **逐点用时（µs）**：**64.96 / 752.53 / 190 700 / 57.91 / 476.79 / 14 922 / 68.45 / 750.28 /
  187 675 / 59.63 / 479.96 / 14 887**（n = 15/64/256/16/50/200/15/64/256/16/50/200）。
- **计分口径**：`分数 = 100 × mean(12 格)[ min(1, tbest_i / 我们_i) ]`，每格 8.333 分。
  所以 **总分不是一个「总用时」竞赛**，只看每格离 `tbest` 多近。
  我们的分数构成：**n=15/16 = 20.9 分（66.7%）**、n=50/64 = 9.4 分（30.0%）、n=200/256 = 1.0 分（3.3%）。
- **⚠ 跑步机**：`tbest` 每天往下掉（今天 n=15 43.0→40.7、n=50 143.5→138.7），
  **同一份代码放几天榜面分数会自己衰减**。跨日分数不可比，只能比「我们自己的时间」。
- **今天 16 笔**（14 笔 12/12，2 笔清零榜面；详见 W480 §0.2）：段 5 向量化 → f32 原语 →
  段 0 镜像三角 + 段 2 carry 去拷贝 → n=200 三项 → 三方合并（31.33）→ `MulAddDst` 融合（同口径 +0.15，榜面 26.68 / 第 4）。
  总时间 474 727 → 410 894 µs。
- **三条线已全部封存（有结构性证明，不是估计）**：n≤16 只能再砍 0~3 条指令（+0.03）；
  n=50/64 结构核占 92.9%/91.1% 且卡 ISA 下限（删光全部非核指令也只 +0.74）；
  n=200/256 撞 ~1e-6 精度地板与多核墙。**单 AIV 机械优化天花板 ≈31.5（score.py 口径）/ ≈27.1（榜面口径），已到达。**
- **已判死**（勿重试）：`kSmlsiz` 25→12；多核（`SyncAll` 本工具链不存在）；cube 做 QL（R 串行构造）；
  抬高 `kN200UbMaxN`；n=200 重排加法结合顺序（必 WA）；`Adds<uint32_t>`（CE）；任何 n=50/64 微优化。
- 换机后「每点 0.3125」的根因仍是**列符号 argmax 口径**（W424），新路径必须继续遵守。

## 快速开始

```bash
# 1) 先看当前状态与结论（唯一权威）
sed -n 1,60p docs/W480-状态总览与变体台账-20261029.md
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
6. **提交 >20 分钟仍 `Running` 就当挂死上报，不要重发**（2026-10-29 叶子 12 那两次挂起 89/27 分钟）；
   判「代码问题 vs 平台问题」只能靠**同队列对照实验**（同期另一发不带该改动的包若 8 分钟 Pass，就是代码问题）。
7. **本地全绿 ≠ 设备正确**：32 B 对齐（`0x800`）、flag、UB 容量、算子支持，hostsim 全部测不出来。
   规则：任何新 UB 缓冲必须有 `GetSize()` 运行期断言；对齐用 `work\w471\align471.py`（符号可证明性，
   能抓 `r*n`/`k*25`/`pad+4`，旧的 `alignscan.py` 只认 `m[...]`）。
8. **est 只能纵向比同 n 的分档**，不能跨 n；est→真机收益按 **×1.6** 折算（标定见 W480 §五）。
9. **不要给 subagent 派「通读 kernel」的任务**：`linalg_eigh.cpp` 已 300 KB，2026-10-29 连续三个会话
   因通读而上下文耗尽、零产出。只给单函数级任务 + `Select-String` 取签名（W460 §四之二 T1→T4 分解）。
10. **原生 API 的 dtype 白名单必须先确认**：`AscendC::Adds` 只吃 half/float/int16/int32，
   传 `uint32_t` 直接 **CE**（2026-10-30 实测，`Adds` 静态断言）。**CE 和 WA 一样清零榜面**。
    ⇒ 用没在本项目用过的原语，先准备好回退包，并把「这一发可能白烧」计入成本。
11. **融合型原语的账面收益要除以 4**：`MulAddDst`（`dst += src0*src1`）真机上拆成乘+加发射，
    只省临时行的读写流量、不省发射槽位 —— 账面省 90 条指令只兑现 ≈13 条（`w502` 实测：
    预测 −4.1%，实得 −0.58%）。价格模型 `t ≈ 16.12 ns×指令 + 10.57 ns×rep + 6.0 µs` 的前提是
    **「写的运算 = 发射的运算」**，融合原语破坏这个前提。
12. **变体纪律**：一次只造一个；`variants/<名>/` 下必须带 `NOTE.md`（生成时就写，含预测与手算分值）
    和 `RESULT.md`（出结果后无论 12/12 还是失败都如实记录，`recorder.py` 自动生成，不手改）。
    失败细节写进 `NOTE.md`。**记录必须放在 `eigh/variants/` 下才会被提交进仓库。**
13. **预测必须给同窗口基准**：每个 NOTE 都要写出手算 `8.333 × (tbest/新 − tbest/旧)`，
    `tbest` 取**同一时间窗口**的读数，否则会把 1~2% 的机器漂移当成信号。

## 内容边界

- **不含**：API key、cookie、账号口令、代理配置、平台凭据、运行期 state/logs/instances。
- **含**：编排代码、探索树数据（公开 submission id）、判分情报（公开 ranking 反推）、实验结论。

## 协作

- 分支：`main` 为稳定；改动走 `feat/<topic>` + PR。
- 提交前自查：`grep -rE 'sk-[A-Za-z0-9]{16,}|ghp_|cannjudge_auth' . --exclude=README.md` 必须为空
  （不加 `--exclude` 会命中本行说明自身，属正常）。
- 提交面体检（仓库外工具）：`python ..\tools\static_check.py --dir <版本目录>`
  （查 UB 预算 / 保护 return / 平台高危词 / 四件 md5；有阻断项就别提交）。
