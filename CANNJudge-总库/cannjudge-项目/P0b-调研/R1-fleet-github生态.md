# R1 · 昇腾/CANN 算子第三方与个人开发者生态调研（GitHub / GitCode / Gitee）

- 调研时间：本轮会话（star / 更新时间均为抓取时点快照，可能已变动）
- 目标赛事：2026 昇腾 AI 行业创新大赛 · **电力行业算子专场**（CANNJudge，CANN 9.0.0 + Ascend 910B + Ascend C）
- 已知官方仓库（cann-samples / asc-devkit / cann-learning-hub / cann-ops-competitions / CATLASS / ops-math / elec-ops-simulation）不在本报告重复列举；但**新发现的官方仓 `cann/ops-solver` 例外列出**（它不在已知清单里，且与 eigh/det/lstsq/pinv/solve 直接相关）。

## 0. 调研方法与覆盖度

| 手段 | 说明 | 覆盖度 |
|---|---|---|
| GitHub REST `/search/repositories` | 约 90 组中英文关键词（Ascend C / AscendC / CANN 算子 / 昇腾算子 / 910B kernel / operator challenge / 赛题名等），共 329 个去重仓库 | 高（仓库级） |
| GitHub `/search/code` | **不可用**（未认证返回 401），因此**无法做全站代码级检索** | 缺失 |
| GitCode 网页搜索（SSR 抓取，`raw.gitcode.com` 可读源码） | 约 40 组关键词 | 中 |
| Gitee | `gitee.com/api/v5/search/repositories` 返回空数组、`search.gitee.com` 为 SPA，**API 检索基本不可用**，仅靠 Bing `site:gitee.com` 间接拿到少量仓库 | 低 |
| Bing 网页检索 | 中文长查询质量差（大量词典/官网噪声），仅有少数有效命中 | 低-中 |
| 已读内容 | 30+ 个仓库的 README 全文/摘要（含关键选手仓库工程说明） | — |

> 检索结论先行：**eigh / 谱分解 / 特征值在昇腾第三方生态中目前是空白**（所有变体关键词 0 命中）；而同赛事（电力专场）已有人公开了 **swiglu** 的完整解题仓库，**是最值得优先复用的对象**。

---

## A. 本赛事（电力行业算子专场 / CANNJudge）第三方与工具链仓库 ★最相关

### A1. 同赛事选手解题仓库（重中之重）

| 仓库 | 链接 | Star | 内容 | 可借鉴点 | 可信度 |
|---|---|---|---|---|---|
| **xingtwo/cann-2132-swiglu** | https://gitcode.com/xingtwo/cann-2132-swiglu | 0 | 赛题 **2132 电力巡检算子 SwiGLU**（CANN 9.0.0 / 910B / NPU_ARCH 2201 / fp16），**判题 8/9**；含 `dianli5/code`（4 个可编辑源文件 + 只读 CMakeLists）、`golden`（numpy golden + 51 用例矩阵 + 泛化性红线自检）、`judge`（题面原文 + 判题记录 + 提交 payload + **赛事与 10 题快照**）、`docs`（STATUS/SUBMIT/CONTEST：平台 API 与规则）、`tools`（离线预检、性能成本模型、tiling 数值链重放）、`skills/cannjudge-submit`（官方提交 CLI） | **本题（swiglu）几乎可直接对标**：题面（输入 `input_x (...,d)` fp16、`weight_1/2 (d,d)` fp16、`bias_1/2 (d,)` **fp16**、`d∈[1,8192]`、`M∈[1,1048576]`、d 可非 32 倍数；精度 `atol=rtol=1e-3`）；无 NPU 时的 numpy golden + 泛化性红线自检流程；离线预检/打包/提交工具链；仅剩 1 个用例差 199 个元素失败（`precision_ratio≈0.9985`）——**说明 fp16 精度是本题主要失分点** | 个人（GitCode 用户） |
| **NJPJI_Yang/elec** | https://gitcode.com/NJPJI_Yang/elec | 0 | "Ascend SwiGLU 算子（CANN 9.0.0 / Ascend910B4）"，仓库名 `elec` | 同赛事另一份 swiglu 实现，可做交叉对比 | 个人 |

> 说明：GitCode 全站以「电力行业算子专场」「电力巡检算子」「2132 算子」等关键词检索，**公开的第三方选手仓库目前只检索到上述 2 个**（其余同赛事仓库可能未公开，或托管在 cannjudge.cn 内部）。

### A2. CANNJudge 平台工具链（第三方，提交/评测/看板）

| 仓库 | 链接 | Star | 内容 | 可借鉴点 | 可信度 |
|---|---|---|---|---|---|
| mojohugo/cannjudge-local-oj | https://github.com/mojohugo/cannjudge-local-oj | 1 | 自托管 Ascend C 评测服务：Web/API/MCP，SSH 到自有机编译计时 + profiler（PipeUtilization/L2Cache/MemoryUB），含官方提交队列集成；harness 面向 910B/`dav-2201`，**已在 CANN 9.0.0 验证** | 本地循环（编译-校验-计时-profiler）自动化；"源码预检 / 单 kernel launch 检查 / 输入修改检测"这套防作弊检验规则，正好是评测平台判分口径的镜像 | 个人 |
| Jiuxiao-yunwai/CannJudge-Better | https://github.com/Jiuxiao-yunwai/CannJudge-Better | 1 | CANNJudge 性能分析与体验增强插件 | 平台性能数据抓取/加速提交反馈 | 个人 |
| winbeau/cannjudge-auto-submit | https://github.com/winbeau/cannjudge-auto-submit | 2 | CANNJudge 自动提交 | 批量提交与成绩记录自动化 | 个人 |
| spdc-elm/cannjudge-cli | https://github.com/spdc-elm/cannjudge-cli | 0 | TypeScript CLI：inspect/submit/track/rank | CLI 化跟踪提交 | 个人 |
| WindustH/cannjudge-cli | https://github.com/WindustH/cannjudge-cli | 1 | CANNJudge CLI | 同上（可对比实现） | 个人 |
| KaranocaVe/CANNJudgeWatcher / richardssheik107-hub/CANNJudgeWatcher | https://github.com/KaranocaVe/CANNJudgeWatcher · https://github.com/richardssheik107-hub/CANNJudgeWatcher | 0 / 0 | 榜单/状态监视 | 榜单轮询 | 个人 |
| Qsd6917/CANNJudge | https://github.com/Qsd6917/CANNJudge | 0 | CANNJudge 相关脚本 | — | 个人 |
| CoderXiaoLiu/CANN_TensorOJ | https://github.com/CoderXiaoLiu/CANN_TensorOJ | 0 | "https://cannjudge.cn 刷题源码" | 同平台其他赛道的题解代码 | 个人 |
| yiyuma/taichi-ascend-s9 · zhangtr__/CANNJudge-Aug · hitLeechi/CANNJudgeDEV · fuyangchenghu/cann-judge · rinalic39/CANNJudge · luanchess/cannjudge-auto-submit · gcw_936MkeKc/cann-judge · zhujianwei-ops/AscendC-Judge | GitCode：https://gitcode.com/zhangtr__/CANNJudge-Aug · https://gitcode.com/hitLeechi/CANNJudgeDEV · https://gitcode.com/fuyangchenghu/cann-judge · https://gitcode.com/rinalic39/CANNJudge · https://gitcode.com/luanchess/cannjudge-auto-submit · https://gitcode.com/gcw_936MkeKc/cann-judge · GitHub：https://github.com/zhujianwei-ops/AscendC-Judge | 0 | 一批 CANNJudge 周边（DEV/Aug/auto-submit/Judge 框架） | 提交与判题流程参考 | 个人 |

### A3. 2026 CANN 挑战赛（同平台其他赛区）选手仓库

| 仓库 | 链接 | Star | 内容 | 可借鉴点 | 可信度 |
|---|---|---|---|---|---|
| TinjiYDon/cann-shanghe-batchmatmulmaxsum | https://github.com/TinjiYDon/cann-shanghe-batchmatmulmaxsum | 0 | CANNJudge **上合预赛** BatchMatmulMaxSum（BMM+Max+Sum 融合）；README 给出**公开判题链接** `https://cannjudge.cn/public/op_challenge_shanghe_prelim/batchmatmulmaxsum` | 证明 CANNJudge 有公开题面页；其仓库结构（docs 题面摘要/答题工作流/提交日志 + src{tiling,host,kernel} + scripts 打包）与本赛事官方模板高度一致 | 个人 |
| Ethon-bit/CANN-BatchMatmulMaxSum | https://github.com/Ethon-bit/CANN-BatchMatmulMaxSum | 0 | 同一赛题的完整专题仓库（含 Python 参考实现 + 标准工程骨架 `op_host/op_kernel/op_api`），含"四种 transpose 布局/非对齐尾块/Cube-Vector 协同"难点拆解 | **标准 Ascend C 工程骨架 + 难点清单写法**可直接套用到我们 9 题；无 NPU 时的 Python golden 自验流程 | 个人 |
| mikoto0418/cann-add-rms-norm-bias | https://github.com/mikoto0418/cann-add-rms-norm-bias | 0 | 西南赛区初赛 AddRmsNormBias；**含 `tools/setup_env.sh` 一键拉 CANNBot（45 个 Ascend C skill）+ asc-devkit/cann-samples/ops-tensor**、HANDOFF.md 交接文档、numpy golden | 本地开发环境脚手架；"本机无 NPU 只能做 numpy 自验 + API 查阅 + 静态检视"的务实路线；**npusim 只支持 950 架构、对 910B 不可用**这一关键情报 | 个人 |
| Luan-Qi/CANN-operator-challenge-2026 · Luan-Qi/CANN-operator-Ladder-2026 | https://github.com/Luan-Qi/CANN-operator-challenge-2026 · https://github.com/Luan-Qi/CANN-operator-Ladder-2026 | 0 | 2026 CANN 算子挑战赛/天梯赛队伍仓库；README 记录 **910B 硬件微架构参数**（UB 256KB、L0A/L0B 64KB、L0C 256KB、L1 1MB、L2 32MB、AICORE 20/chip） | 不用上板即可拿到的 tiling 预算参数表 | 个人 |
| xingtwo（同 A1）dianli5/tools | 见 A1 | — | tiling 数值链重放 / 性能成本模型 / 910C 上板与判决性实验 | 无 NPU 时的"成本模型驱动调优"方法 | 个人 |
| wzc386/addrmsnormbias · qq_31621911/AscendC_Ops_UnPack · Unknwn/rotaryposemb · infinite-galaxy-Art/Cann · boundless-oceans/batch-matmul-max-sum | GitCode：https://gitcode.com/wzc386/addrmsnormbias · https://gitcode.com/qq_31621911/AscendC_Ops_UnPack · https://gitcode.com/Unknwn/rotaryposemb · GitHub：https://github.com/infinite-galaxy-Art/Cann · https://github.com/boundless-oceans/batch-matmul-max-sum | 0 | 竞赛题解/初赛试题/UnPack/RoPE 等散点实现 | 单题代码参考 | 个人 |

### A4. 电力行业算子（官方 SIG 的第三方镜像/关联）

| 仓库 | 链接 | Star | 内容 | 可信度 |
|---|---|---|---|---|
| hicann/elec-ops-simulation · hicann/elec-ops-inspection · hicann/elec-ops-prediction | https://github.com/hicann/elec-ops-simulation 等 | 0 | 与官方 `cann/elec-ops-*` 同名同内容的 GitHub 侧镜像（电力仿真/巡检/预测算子库；simulation 现仅 `accumulate_nv2` 已发布） | 镜像/第三方 |
| m0_74790299/elec-ops-prediction | https://gitcode.com/m0_74790299/elec-ops-prediction | 0 | GitCode 上同名镜像 | 镜像/第三方 |
| cann/elec-ops-simulation / inspection / prediction（GitCode 正源） | https://gitcode.com/cann/elec-ops-simulation | — | 电力 SIG 正源（已知官方，此处仅备注 GitCode/ GitHub 双托管） | 官方 |

> 注意：电力三仓当前只有 `accumulate_nv2` 已发布，**未包含我们 10 题中的任何一个**，因此没有"官方现成实现"可抄；但 `cann/ops-solver`（见 E 节）值得单独核查。

---

## B. 历届昇腾/CANN 算子比赛选手题解仓库（S2–S9、冠军赛、其他赛事）

### B1. 高价值：完整赛题集 + 技术说明

| 仓库 | 链接 | Star | 内容 | 可借鉴点 | 可信度 |
|---|---|---|---|---|---|
| **sunkafei/ascend-operator-challenge-final** | https://github.com/sunkafei/ascend-operator-challenge-final | 4 | 2024 **年度冠军赛**题解（队伍 0xCCCCCCCC） | 冠军级题解 | 个人 |
| sunkafei/ascend-operator-challenge2 | https://github.com/sunkafei/ascend-operator-challenge2 | 8 | S2 性能赛道 | 性能赛道完整实现 | 个人 |
| sunkafei/ascend-operator-challenge3 · ascend-operator-challenge · Pdist | https://github.com/sunkafei/ascend-operator-challenge3 · https://github.com/sunkafei/Pdist | 1 / 1 / 1 | S3、S1 代、S2 决赛题 Pdist | Pdist（成对距离）与 det/lstsq 类数值题的访存模式相近 | 个人 |
| **ShwStone/Ascend-Champion-2** | https://github.com/ShwStone/Ascend-Champion-2 | 0 | 第二届年度冠军赛（挑战性能命题）**总排名第一**（isnan 第 3、erfinv 第 2）；README 详述 Tiling 三件套（1024B 对齐分块 / UB tile 容量反推 / AIV 多核均分+尾核）与 **erfinv 分段 Horner 多项式逼近**、fp16 无分支低阶逼近、bf16→fp32 计算再回落、双缓冲 | **tiling 模板 + 超越函数近似技法**是 eigh 里三角函数/开方近似的直接参考 | 个人（西安交大队伍） |
| ShwStone/Ascend-S7 | https://github.com/ShwStone/Ascend-S7 | 5 | S7 赛季源码 | 同上 | 个人 |
| **Gemo555/ascend-s9-operator-journey** | https://github.com/Gemo555/ascend-s9-operator-journey | 0 | S9 复盘：902 支队伍第 7 名，五题（Concat 307μs/Greater/IndexAdd/Transpose/SquareSumV1）均进前十；含题解、技术文章、成绩数据说明 | 赛题方案 + 每题的 μs 级成绩基线；写作结构可仿 | 个人（华科） |
| **X-BoBoowen/ascend-s9-operators** | https://github.com/X-BoBoowen/ascend-s9-operators | 0 | S9 五题完整工程（42KB README）：每题独立实验目录、1061 用例正确性回归、A/B 聚合实验、**明确的"否决/回退"记录**（S02F vs S03E 差 1.13% 判定否决）、不看隐藏用例、不写公开 case 专用分支 | **工程纪律范本**：泛化性红线 + 版本 A/B + 正式提交包审计，非常适合我们"9 题合格版 + eigh 主攻"的推进方式 | 个人 |
| linnlh/ascendc-competition-s3 · ascendc-competition-s7 · ascendc-2024-final | https://github.com/linnlh/ascendc-competition-s3 等 | 2 / 0 / 0 | S3 基础赛道 10 题（Softmax/Div/NotEqual/Asinh/AsinhGrad/ScatterElements/NMS/IsClose/LogSumExp/ReplicationPad2d）逐题 README + 与 benchmark 的性能对比表；性能赛道 NLLLoss 15.28μs | **逐题 README + 性能对照表**的模板；S3 十题列表可评估题面难度分布 | 个人 |
| StubbornCalf/AscendC-S2Preliminary | https://github.com/StubbornCalf/AscendC-S2Preliminary | 2 | S2 初赛 AC 题目代码 | 早期赛季 basline | 个人 |
| Aklice-new/Huawei-Shengteng-s2 · PotatoNU/S2FundamentalTrack_TITR_OpenSource | https://github.com/Aklice-new/Huawei-Shengteng-s2 · https://github.com/PotatoNU/S2FundamentalTrack_TITR_OpenSource | 0 / 1 | S2 性能赛道（初赛+复赛）、S2 基础赛道 | 早期赛季对照 | 个人 |
| Qeeweew/AscendC-S4 | https://github.com/Qeeweew/AscendC-S4 | 1 | S4 挑战性能命题：**复数矩阵乘**（4×实数乘法→3 次乘法 Karatsuba 式分解、实虚交错内存布局、TILE 分块、多核并行、专用矩阵指令） | **复数运算在昇腾上的可行工程路线**（eigh 若需复数中间量可参考） | 个人 |
| XKevin63/ascendC-S4-Base · ascendC-S5-Base | https://github.com/XKevin63/ascendC-S4-Base · https://github.com/XKevin63/ascendC-S5-Base | 0 | S4/S5 获奖代码公开 | 获奖基线实现 | 个人 |
| zzh-stable/ascend-s5 | https://github.com/zzh-stable/ascend-s5 | 0 | S5 "-1us 队"开源仓库 | 赛季题解 | 个人 |
| JasperXzy/AscendC-S7 | https://github.com/JasperXzy/AscendC-S7 | 0 | S7 挑战性能命题源码（11k） | 赛季题解 | 个人 |
| heiheiha798/Ascend-Kernels-S8 | https://github.com/heiheiha798/Ascend-Kernels-S8 | 1 | S8 赛季 **Assign 单项第 3** | 名次级实现 | 个人 |
| xxxkkw/S4 · Cishoon/AscendC-S4-Basic · kgcyyds/S4 · bubu-12/Ascendc-S4 · 2044145178/AscendC_S4 · winfan1314/AscendC-S4-Base · Yhorm26/Ascend_S3 · wenyi1989/AscendC-S3 · g1050/ascend_c_op | 见各仓库名（GitHub 搜索 `AscendC-S4` / `算子挑战赛`） | 0–1 | S3/S4 赛季提交工程（多为单文件级） | 题面实现对照 | 个人 |
| ATlantisMo-Zhang/hccl-scatter-2026 | https://github.com/ATlantisMo-Zhang/hccl-scatter-2026 | 1 | 2026 HCCL 通信库创新大赛东北赛区 Scatter 算子（初赛 AICPU / 决赛 CCU），决赛第 18 名 | 同生态通信侧赛事，了解 CCU 编程模型 | 个人 |
| ShiqiChen951/xingchen-ascendc-operators | https://github.com/ShiqiChen951/xingchen-ascendc-operators | 0 | **中国电信星辰杯**高校 AI 算子开发挑战赛 A 组：Sparse Softmax / mHcPre / DenseLightningIndexer | 另一条赛事线的选题与写法 | 个人 |
| Celkryos/202604cannoptest · OWOMoronityQWQ/cann-learn-2026-9-v0.1 · ZRUN258/Gelu · ZYFLYT/cann-kernel-developing | https://github.com/Celkryos/202604cannoptest（其余同名搜索） | 0 | 2026 CANN 算子测试赛留档 / 月度学习记录 / **CANN 实训营大作业 Gelu** | 实训营作业难度参考 | 个人 |

### B2. 赛区/官方向仓库（GitCode，作为可检索的题面入口）

- `cann-competition/2026CANNOperatorChallenge`（统一报名入口，Bing 命中的官方页）
- `cann-competition/2026CANNOperatorChallenge_JiangshanDivision`、`ai_hub/2026CANNOperatorChallenge_JiangshanDivision`（江山赛区）
- `cann-competition/2026JuneCANNOperatorLadderCompetitiion`（天梯赛）
- `cann-competition/xingchenbei` / `xingchenbeiB` / `xingchengbeiA`（星辰杯）、`cann-competition/2026CANNOperatorChallenge`
- `Ascend-Kunpeng_Tech_Ecosystem/Ascend-innovation-contest-{beifang,beijing,huadong,huanan,huazhong,jiangsu,shanghai,xibei,zhejiang}`（昇腾 AI 创新大赛各赛区仓，含往届赛题/资料）

> 以上均为官方/赛区组织仓，非第三方；列出是为了**从赛区仓反查同赛选手与题面**。

---

## C. 学习资料 / 知识库 / 开发工具（第三方个人，提升 9 题开发效率）

| 仓库 | 链接 | Star | 内容 | 可借鉴点 | 可信度 |
|---|---|---|---|---|---|
| **boom1999/ascendc-develop-markdown** | https://github.com/boom1999/ascendc-develop-markdown | 3 | 把 hiascend 官方文档转成 **3742 篇可检索 Markdown（~35MB，含 910D 扩展知识 ~2000 篇、API 参考 863 篇）** + Claude Code skill | **本地可 grep 的官方 API 手册**，比在线查文档快一个数量级；对我们 9 题查 API 语义极实用 | 个人 |
| BadFatCat0919/ascendc-op-develop-guide | https://github.com/BadFatCat0919/ascendc-op-develop-guide | 1 | 在线书籍式 AscendC 开发手册（基础概念/硬件/编程/精度标准/Tiling/内存/流水/API/调优/进阶：RegBase、SIMT、NDDMA、CCU）+ 习题 | 精度标准与 Tiling 章节适合作为队伍内部培训材料 | 个人 |
| Lyxot/Ascend-C-Docs | https://github.com/Lyxot/Ascend-C-Docs | 0 | Ascend C 文档 Markdown（CANN 8.2.RC1）：算子开发/API/工具/最佳实践 | 另一份离线文档源（版本较早，用作对照） | 个人 |
| Suquster/ascend-operator-dev | https://github.com/Suquster/ascend-operator-dev | 0 | 零基础昇腾算子开发学习指南 | 新人 onboarding | 个人 |
| **learning-chip/ascendc-samples** | https://github.com/learning-chip/ascendc-samples | 2 | **极简**算子样例 + PyTorch 调用（摆脱官方复杂 cmake/bash 包装），用二进制信号量 API 写并发 | 想快速验证 kernel 想法时的最小骨架；官方 docker（quay.io/ascend/cann:8.0.rc3-910b）用法 | 个人 |
| learning-chip/docker_ascend_dev · huawei-csl/docker_ascend_dev | https://github.com/learning-chip/docker_ascend_dev · https://github.com/huawei-csl/docker_ascend_dev | 1 / 3 | 算子 kernel 开发用 Dockerfile | 环境一致性 | 第三方（华为 CSL 组） |
| **Cryspia/cann-api-explorer** | https://github.com/Cryspia/cann-api-explorer | 0 | 对 **CANN 9.1.0-beta.1 每个 API 写最小可运行示例**，在 **cannsim 无卡仿真（CAModel）** 下跑并记录性能报告 | **无 NPU 也能跑示例验证 API 语义**（注意：另一仓库指出 npusim/cannsim 仅支持 950 架构，910B 需谨慎） | 个人 |
| Cryspia/cann-on-gpu | https://github.com/Cryspia/cann-on-gpu | 0 | 在普通 GPU 上运行/验证 CANN/AscendCL 算子代码的后端移植层 | 无 NPU 时的行为验证（结果不可直接用于精度结论） | 个人 |
| **KernelHive/ascendc-skill** | https://github.com/KernelHive/ascendc-skill | 15 | 昇腾/CANN 开发 Skills 仓：kernel 脚手架生成、性能优化分析、CUDA/CPU→NPU 迁移、文档更新 | 把重复劳动工具化；可借鉴其"脚手架 + 优化分析"提示词结构 | 第三方（agent 工程） |
| baicai-1145/ascend-dev-skill · Ack508/codex-cannbot-ascendc-kernel-direct | https://github.com/baicai-1145/ascend-dev-skill · https://github.com/Ack508/codex-cannbot-ascendc-kernel-direct | 0 / 1 | Ascend 开发 agent skill（AscendC/CCE/Runtime/PTO-ISA）、cannbot kernel 直调 codex 版 | 直调（kernel launch）工程配置 | 个人 |
| **w568w/AscendC-clangd-demo** | https://github.com/w568w/AscendC-clangd-demo | 15 | 让 Ascend C 在 VSCode 里用 clangd 正常补全/跳转（毕昇编译器私有 LLVM 15 分支导致 IDE 支持差）；分「Kernel 直调工程」与「自定义算子工程(opgen 分支)」两种范式 | **开发体验基建**：语法补全能显著加速 9 题并行开发 | 个人 |
| m-rui001/ascend-c-operator-dojo | https://github.com/m-rui001/ascend-c-operator-dojo | 1 | 59 轮"设计-实现-对比-复盘"自训：Add/Softmax/ReduceSum/LeakyReLU/Broadcast/Matmul/MIX 融合/TBufPool 内存语义/流水/AtomicAdd/RMSNorm/Gelu/AddLayerNorm/HardEvent/Silu/foreach 等，每轮带 DESIGN.md | **按主题逐轮训练的目录结构**，很适合我们 9 题的实现节奏参考；含内存与事件体系的实操笔记 | 个人 |
| Gemo555/ascend-c-optimization-notes | https://github.com/Gemo555/ascend-c-optimization-notes | 0 | 优化实践文章（数据搬运/分核/UB 分配/流水 + 实验对照，成功与失败尝试都留），配套纯 Python 成本模型脚本 | **无 NPU 也能做的容量/地址关系推导**（`tiling_budget.py` 思路） | 个人 |
| Zerone-CS/Ascend-C-DB · Flynn919/AscendC-operator-development · Suquster · Ack508/Ascendc · wxxcl0825/AscendC_Template · xqnmqx/ascend-c-samples · InternetMan-Wuju/Matmul_tutorial · cskujou/ascendc-operator-demo · HC-Skadi/ascendc · xxchen86/AscendC-Operators · Golden-Irises/AscendC · wenyi1989/AscendC · qingyiyi/Ascend_operator | https://github.com/Zerone-CS/Ascend-C-DB 等 | 0–1 | 算子开发知识库/模板/示例合集（VecAdd、Matmul、Im2Col、Pool、Sigmoid、Tanh、GeluV2、TensorEqual…） | 模板与样例速查；`AscendC_Template` 可直接作为工程起点 | 个人 |
| RevolutionLA/AscendMate | https://github.com/RevolutionLA/AscendMate | 4 | 昇腾环境搭建/微调/推理/算子开发手册（"一指禅"） | 环境与部署背景知识 | 个人 |
| **HIT1920/TilingSolver** | https://gitcode.com/HIT1920/TilingSolver | 0 | 基于 Ascend C 的 **Tiling 参数自动求解工具**：按形状/数据类型自动算理论最优 tiling，支持 MatMul 与 Vector 算子、可自定义平台参数 | **直接可用于 9 题的 tiling 预算（UB/L1/L0 切分、多核切分）** | 第三方（哈工大） |
| HIT1920/AscendCBook · AscendOpTest · OpenBOAT | https://gitcode.com/HIT1920/AscendCBook · https://gitcode.com/HIT1920/AscendOpTest · https://gitcode.com/HIT1920/OpenBOAT | 0 | 教材 / 算子测试框架 / OpenBOAT 工具 | 教学材料与测试框架 | 第三方（哈工大） |
| Sunye1213106/ascendc-codemap-mcp · AscendC-Pilot · duoduoyi6/ascendC_debug_agent · MagicBowen/optest · xiong-ZH-zq/Ascend-C-Evaluater · Westreety/Code-Review-Agent-for-Ascend-Operators · 123456789qaws/AscendC-Flow · yeswecann/ascendc-precision-debug · zhong-zixin/ascendc-sync-audit | https://github.com/Sunye1213106/ascendc-codemap-mcp 等；GitCode：https://gitcode.com/yeswecann/ascendc-precision-debug · https://gitcode.com/zhong-zixin/ascendc-sync-audit | 0–6 | 面向 agent 的 AscendC CodeMap MCP、调试 agent、算子测试框架、评测器、代码评审 agent、同步审计（HardEvent 审计） | **精度/同步类审计工具**对 eigh 这类多步数值算子的死锁与精度问题排查很有价值 | 个人 |
| iremembermyname/AscendTritonGenerator · EmmmaEric/Helix · wzd2502/evo_pangu · KuaaMU · ChaosWang666/AscendC-Kernel-Agent · lightnateriver/cann-opt-lab · Nanqipro/CANN-Op-Tuner · sunruizhesrz/CANNBot-CANNBench-Optimizer · Bo1222/CannAgent | https://github.com/iremembermyname/AscendTritonGenerator 等 | 0–3 | 算子自动生成/迁移/验证 agent 系列（Triton 生成、Helix、知识增强演化、CANNBench 迭代优化） | "用 agent 提升算子产出效率"的现成方案；CANNBench 迭代闭环可借鉴为我们的回归框架 | 第三方/个人 |
| lllyys/op_ascendc_cudac | https://github.com/lllyys/op_ascendc_cudac | 0 | CUDA 与 AscendC 算子开发对照（Ascend 950PR，SIMT+SIMD 混合） | 从 CUDA 迁移思路看 Ascend C 的差异（注意是 950 架构） | 个人 |
| Tridu33/HeterogeneousComputingOpsDevTemplate | https://github.com/Tridu33/HeterogeneousComputingOpsDevTemplate | 6 | 异构算子开发模板（CPU SIMD/CUDA/Ascend NPU 统一） | 多后端模板组织方式 | 个人 |
| jnulzl/Ascend-cann-6.3 · Qsd6917/CANNJudge · Flynn919/AscendC-operator-development | https://github.com/jnulzl/Ascend-cann-6.3 等 | 2 / 0 / 0 | 旧版 CANN 存档、CANNJudge 脚本、算子开发学习记录（散点，价值有限） | 版本兼容性对照 | 个人 |
| Sunye1213106/ascendc-codemap-mcp（补充） | https://github.com/Sunye1213106/ascendc-codemap-mcp | 6 | 为编码 agent 提供 AscendC 算子 CodeMap 的 MCP 服务 | 让 agent 精准定位算子源码结构 | 个人 |

---

## D. 高性能算子实现库（第三方工程，可直接抄结构/技巧）

| 仓库 | 链接 | Star | 内容 | 可借鉴点 | 可信度 |
|---|---|---|---|---|---|
| ShuyuanGe/ascendc-matmul | https://github.com/ShuyuanGe/ascendc-matmul | 0 | 高性能 Matmul kernel 与优化实践（Ascend NPU） | Matmul 分块/流水/双缓冲工业写法；**若 eigh 走"分块 + 高效 matmul"路线必需** | 个人 |
| **TruNcat3/ascend-fft** | https://github.com/TruNcat3/ascend-fft | 0 | **AscendC 复数 FFT**（Ascend910_9382，方法学移植自其 cuButterfly），宣称对 CANN 原生复数算子 49:0；参数化设计空间 + 成本模型 + 实测回填选 Plan | **复数数据布局、蝶形/分阶段 kernel、跨阶段同步**的最佳参考；作者是中科大研究员，工程质量高 | 个人（高校研究者） |
| QingCheng-AI/ascend-kernel | https://github.com/QingCheng-AI/ascend-kernel | 7 | 赤兔（Chitu）推理引擎用的 Ascend C kernels | 生产级 kernel 组织方式 | 第三方 |
| ddddwee1/ascend_fla_dev · guji0708/ascend-npu-linear-attention · So-cean/mamba-ascendc | https://github.com/ddddwee1/ascend_fla_dev · https://github.com/guji0708/ascend-npu-linear-attention · https://github.com/So-cean/mamba-ascendc | 1/0/1 | linear attention 系（GDN/KDA/DeltaNet）、Mamba2 SSD 的 Ascend C 实现与优化 | 长序列分块 + 状态传递写法（与"分块 QR/谱分解"的流水结构相似） | 个人 |
| llrnb666-arch/HPC101-AscendC-FusedRMSNorm | https://github.com/llrnb666-arch/HPC101-AscendC-FusedRMSNorm | 1 | 910B 上 Fused Add+RMSNorm kernel | 融合算子 + 910B 实测数据 | 个人 |
| XunuoXie/Rewrite-optimization-of-Pdist-operator-based-on-Ascend-C | https://github.com/XunuoXie/Rewrite-optimization-of-Pdist-operator-based-on-Ascend-C | 1 | 华为比赛 pdist 算子重写优化 | 距离矩阵类数值算子的分核与向量化 | 个人 |
| youyve/SovleEx · youyve/GroupNormV2 | https://github.com/youyve/SovleEx · https://github.com/youyve/GroupNormV2 | 2 / 1 | SolveEx（求解类？）、GroupNorm 的 Ascend C 实现 | 命名与题面接近"求解"的算子实现 | 个人 |
| wanghemeng/AscendCL_GEMM | https://github.com/wanghemeng/AscendCL_GEMM | 8 | 早期 GEMM 示例（2022） | 历史 baseline | 个人 |
| lrisguan/ascend-matvec-benchmark | https://github.com/lrisguan/ascend-matvec-benchmark | 5 | AscendC 与 MindSpore 的 matvec（矩阵×向量）基准对比 | **matvec 性能基线**（eigh 的 Jacobi/Lanczos 迭代核心就是 matvec） | 个人 |
| willion-47/Ascend_C_GeluV2 · Ascend_C_TensorEqual · ruzhai/TanhCustom · Eric2007-sudo/TanhCustom · Jacksx20/AscendC_Sigmoid · William-FIG/AscendC-SigmoidCustom-Operator · zly2006/SigmoidCustom-AscendC | https://github.com/willion-47/Ascend_C_GeluV2 等 | 0–3 | 单算子实现（GeluV2/TensorEqual/Tanh/Sigmoid，部分含 CANN 9.0.0 fp16 与"无需 NPU 的离线自测"） | **"无 NPU 离线自测"套路**；fp16 精度处理细节 | 个人 |
| Wangsong95/ascend-decoding-turbo | https://github.com/Wangsong95/ascend-decoding-turbo | 2 | 基于 CCE/Triton 的 Transformer decoding 极致性能算子优化（明确规避 Ascend C 头开销） | 语言选型参考：何时该上 CCE/Triton 而非 Ascend C | 个人 |

---

## E. 线性代数 / 数值计算在昇腾生态的现状（eigh 专项）

### E1. 直接相关的第三方实现（稀缺）

| 仓库 | 链接 | Star | 内容 | 可借鉴点 | 可信度 |
|---|---|---|---|---|---|
| **wangl-dev/cholesky_reference** | https://github.com/wangl-dev/cholesky_reference | 0 | **Ascend NPU 上的 Cholesky 分解参考实现**（C++/CANN，CMake，含性能基准与数值校验套件；README 自述面向"求解线性方程组"场景） | **目前公开生态中唯一与"矩阵分解"直接相关的 Ascend 实现**：其 kernel 拆分/校验套件/精度验证方式，是最贴近 eigh（谱分解同样要 Cholesky/QR 风格的分块与回代）的参考；**但需实测仓库成熟度**（README 出现过 `-- Building for: NMake Makefiles` 的报错片段，说明可能未整理完） | 个人 |
| **cann/ops-solver**（官方，未在已知清单） | https://gitcode.com/cann/ops-solver | — | CANN 官方**求解类算子库**（GitCode `cann/` 组织下，与 ops-math/ops-nn/ops-cv/ops-transformer/opbase/cann-bench 同族） | **必须优先核查**：其中是否已有 `eigh`/`solve`/`det`/`lstsq`/`pinv` 的官方实现或接口（若有，eigh 题可直接对标接口语义与数值口径；若无，则确认这是本次比赛要求"自研"的部分） | 官方 |
| TruNcat3/ascend-fft | https://github.com/TruNcat3/ascend-fft | 0 | 见 D 节：复数域 kernel 工程范式（复数布局、分阶段流水、Plan 选择） | eigh 若采用"复数中间量/相位计算"或需做复数旋转，可直接借鉴其复数布局与同步策略 | 个人 |
| Qeeweew/AscendC-S4 | https://github.com/Qeeweew/AscendC-S4 | 1 | 见 B1：复数矩阵乘的实现与优化（实虚交错、3 乘法分解） | 复数乘加/内存布局 | 个人 |
| OP-DSL/tridsolver | https://github.com/OP-DSL/tridsolver | 7 | **三对角求解器**（CPU/GPU 侧数值库，非昇腾） | 算法侧参考：Householder 三对角化后的 `dsteqr` 风格求解是 eigh 的关键步骤；其分块/并行策略跨硬件仍可借鉴 | 第三方（学术） |
| hkdickyko/pinverse · Ascend-SACT/vipe-npu · gcw_FwMZJGwO/OpenSparseBLAS · yanhekaiyuan/OpenSparseBLAS | https://gitcode.com/hkdickyko/pinverse · https://gitcode.com/Ascend-SACT/vipe-npu · https://gitcode.com/gcw_FwMZJGwO/OpenSparseBLAS · https://gitcode.com/yanhekaiyuan/OpenSparseBLAS | 0 | 检索词命中的 `pinv` / `lstsq` / BLAS 项目（**需逐个确认是否为昇腾算子工程**；从命名看多为非昇腾或纯算法） | 命名与题面相关性提示，不建议直接复用 | 个人/第三方 |

### E2. eigh 专项检索结论（重要）

1. **第三方生态无 eigh/特征值/谱分解的昇腾实现**：检索 `eigh ascend`、`eigenvalue ascend npu`、`eigh CANN operator`、`jacobi eigenvalue ascend`、`tridiagonal ascend npu`、`lanczos ascend`、`ascend linear algebra operator`、`CANNJudge eigh`、`eigh 电力` 等 20+ 变体，**除无关同名词（EightPuzzle 等）外命中为 0**。
2. **可复用的只是"零件"**：Cholesky（wangl-dev）、复数工程（ascend-fft / AscendC-S4）、matmul/matvec 基线（ShuyuanGe、lrisguan）、tiling 自动求解（HIT1920/TilingSolver）、无卡仿真与精度审计工具（Cryspia、yeswecann/ascendc-precision-debug）。
3. 因此 eigh 的**算法落地必须自研**，建议把主要调研精力转向：官方 `ops-solver` / `ops-math` 的接口语义与精度口径、以及本报告 B1 中的**冠军级 tiling/流水模板**。

---

## F. 竞赛平台与情报线索

| 线索 | 说明 |
|---|---|
| `https://cannjudge.cn/public/op_challenge_shanghe_prelim/batchmatmulmaxsum` | CANNJudge **存在公开赛道页**（前端为 SPA，`/app.js`；抓取 HTML 只有壳）。可用浏览器打开核对我们的赛道是否有公开页与题面 |
| GitCode `cann-competition/*` | 官方赛事组织及其分赛区仓（上合/江山/西南/星辰杯/天梯赛），可反查题面与同赛选手 |
| GitCode `gitcode.com/xingtwo/cann-2132-swiglu` 的 `dianli5/judge/`、`docs/CONTEST.md` | 自述包含「题目原文 + **赛事与 10 题快照** + 平台 API 与规则 + 官方提交 CLI」；本次调研仅取到 README 与部分文件（`docs/CONTEST.md`、`AGENT_BRIEF.md` raw 返回 403，其余路径需在浏览器中查看）——**建议人工打开该仓库 `dianli5/` 目录补齐（10 题快照可能就是我们的题面清单）** |
| 物流/环境情报 | `mikoto0418` 仓库明确指出：**npusim 只支持 Ascend 950，对 910B 不可用**；本机无 CANN/NPU 时只能做 numpy 自验 + 静态检视，上板只能靠 CANNJudge |
| 硬件参数（免上板） | UB 256KB / L0A 64KB / L0B 64KB / L0C 256KB / L1 1MB / L2 32MB / AICORE 20 per chip（来源 Luan-Qi 仓库，910B 实测 npu-smi） |

---

## G. 总结

### G1. 最重要的 5 条发现

1. **同赛事同题仓库存在且质量高**：`xingtwo/cann-2132-swiglu`（GitCode，判题 8/9）公开了 swiglu 的完整题面（含 fp16 输入、`d∈[1,8192]`、`M≤1048576`、`d` 可非 32 倍数、`atol=rtol=1e-3`）、numpy golden + 51 用例矩阵、泛化性红线自检、离线预检/打包/提交工具链，并自述还含「赛事与 10 题快照」。**swiglu 可直接对标**。
2. **`cann/ops-solver` 是此前清单遗漏的官方求解算子库**（GitCode `cann/` 组织，与 ops-math/ops-nn 同族），必须第一时间核查是否已含 `eigh/solve/det/lstsq/pinv`，这决定 eigh 是"对标接口"还是"完全自研"。
3. **eigh 在第三方生态完全空白**（20+ 关键词 0 命中）；可复用的只有零件：`wangl-dev/cholesky_reference`（唯一矩阵分解类 Ascend 实现）、`TruNcat3/ascend-fft`（复数 kernel 工程范式）、`ShuyuanGe/ascendc-matmul`（高性能 matmul）、`lrisguan/ascend-matvec-benchmark`（matvec 基线）、`HIT1920/TilingSolver`（tiling 自动求解）。
4. **历届竞赛题解可直接作为 9 题的工程模板**：`ShwStone/Ascend-Champion-2`（冠军，tiling 三件套 + 分段 Horner 逼近 + fp16 无分支低阶逼近）、`X-BoBoowen/ascend-s9-operators`（五题工程纪律：1061 用例回归、A/B 否决记录、不看隐藏用例、不写公开 case 分支）、`linnlh/ascendc-competition-s3`（逐题 README + 性能对照表范式）、`Gemo555/ascend-s9-operator-journey`（第 7 名五题成绩基线）。
5. **无 NPU 环境的开发闭环已有人铺好**：`boom1999/ascendc-develop-markdown`（3742 篇官方文档转 Markdown，可 grep）、`mojohugo/cannjudge-local-oj`（自托管 910B+CANN 9.0.0 评测，含 profiler 指标与防作弊检查）、`mikoto0418` 的 `setup_env.sh`（CANNBot 45 skill + 三方仓 + numpy 自验）、`Cryspia/cann-api-explorer`（API 最小示例 + cannsim 无卡仿真）、`w568w/AscendC-clangd-demo`（IDE 补全）。

### G2. 分类计数（本报告收录）

| 类别 | 数量（条目） |
|---|---|
| A 本赛事（电力专场 / CANNJudge）选手与工具链 | 约 26 |
| B 历届算子挑战赛（S2–S9/冠军赛/其他赛事）题解 | 约 32 |
| C 学习资料 / 知识库 / 开发工具（第三方） | 约 40 |
| D 高性能算子实现库（第三方工程） | 约 20 |
| E 线性代数/数值计算专项 | 约 8（含官方 ops-solver） |
| F 平台与情报线索 | 6 |
| 合计 | **约 125 条（去重后 GitHub 候选池 329 个仓库，其中昇腾相关约 244 个）** |

### G3. 检索局限（供后续补齐）

- GitHub **代码搜索不可用**（未认证 401），因此"某仓库里是否藏着 eigh kernel"这类判断只能靠 README/目录人工确认；建议后续用有 token 的会话或 `gh` CLI 做 `search/code` 补一轮。
- **Gitee 无有效 API 检索**（v5 search 返回空、search.gitee.com 为 SPA），Gitee 侧生态基本未覆盖；如需补，建议人工在浏览器检索 `gitee.com` 关键词「昇腾 算子」。
- GitCode **目录级浏览受限**（`tree`/`blob` 页面为客户端渲染，raw 对部分文件返回 403「暂不支持预览」）；`xingtwo/cann-2132-swiglu` 的 `dianli5/judge/` 与 `docs/CONTEST.md` 需人工打开补全。
- 本报告 star 数为抓取时点快照；多数个人仓库 star 为 0–8，**评估价值应以内容/README 质量为准，而非 star**。
