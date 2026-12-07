# CANNJudge 总库 · 导航总索引

> **一次性大归档**（2026-10-11 夜）：把 eigh 攻关的**全部资料 + 程序 + 性能设计方法**收进本目录。
> 主交付 = 本目录；另在桌面根留有开工钩子 `../CANNJudge-工作流钩子.md`（与本库内 `00-规范与钩子/工作流钩子.md` 同内容）。
> **本库是 CANN 相关会话的唯一归档入口**——开工先读本文件 + `CHANGELOG.md` 最近 3 条 + `00-规范与钩子/工作流钩子.md`。
> **2026-10-19 更新**：新增 `05-真机与W15-20261019/`（真机通道 + W15 五发 + 两组并行工作流）；
> `00-规范与钩子/10agent-并行工作流-INDEX.md`（10 并发 agent 体系）；`01-核心资产/lstsq工程/`（lstsq 全量）。

---

## 一、目录结构导航

```
CANNJudge-总库/
├── README.md                    # 本文件（总索引）
├── CHANGELOG.md                 # ★ 提交与版本日志（时间倒序，每版一条）
├── 00-规范与钩子/
│   ├── 工作规范.md               # ★ 用户钦定的 5 条未来会话规范
│   ├── 工作流钩子.md             # ★ 开工检查单（= 桌面根同名文件）
│   └── 错误与教训.md             # 已知踩坑汇总（按主题）
├── 01-核心资产/                  # 程序与源码
│   ├── eigh工程/                 # eigh 完整工程（submit/ versions/ ref/ tools/ src/ docs/ proto/ work/ …）
│   │   ├── submit/               #   官方 7 文件工程（含 check_build.sh）
│   │   ├── versions/             #   ★ 版本快照（"每一版备份"所在地）
│   │   ├── ref/                  #   numpy 参考实现 / 官方模板 / 验收契约 / 用例
│   │   ├── tools/                #   cannjudge_cli 等
│   │   ├── src/                  #   开发工作区源码
│   │   ├── docs/                 #   工程文档（17 份）
│   │   └── proto/ work/ official-template/   # 官方形态原型 / 6 路并行产出 / 官方题目包原件
│   ├── 提交机器人/                # 收 *.js + package.json + src/ + 操作手册（排除 profile/node_modules 等）
│   ├── 平台提交存档/              # ★ _mine：平台权威 submission JSON + 源码（4 份：6acb1118/6acb12d5/6acb447a/6acb49f1）
│   ├── workflow-v1/              # 固化工作流脚本（submit/pull-results/dispatch/gen-payload）
│   ├── 符号研究实验/              # ★ 31 文件（.py 实验脚本 + .log 原始记录；2026-10-11 夜自 /tmp 补收）
│   └── 官方参考-cheevj/           # ★ ops-solver 全量 183 文件（2026-10-11 夜自 /tmp 补收）
├── 02-资料/                      # 文档与情报
│   ├── 项目档案/                  # P0a/P0b 调研（含 csdn cheevj 文摘、官方文档抓取）
│   ├── 侦察与情报/                # 平台 API 侦察数据 + vibecoding 群情报
│   ├── 入队指南/                  # ★ 报名入队全流程 + 建群资料包（比赛介绍/路径/API 端点/资料索引）
│   ├── 交接与快报/                # 两份交接文档 + 进展快报 + 组队话术
│   ├── 免费模型渠道/              # ★ 高性能模型来源总清单 / 账号台账 / 注册机会话 / 渠道调研
│   └── 开发记录/                  # ★ PROGRESS-20261011（完整工作记录）/ SUMMARY-round1 / round1 / critique1
├── 03-性能设计/
│   └── 性能设计方法集.md          # ★ 所有已知可能带来性能提升的设计方法（弹药库）
└── 04-历史存档/
    └── cannjudge-eigh-submit-old/  # 10-10 的旧提交副本

【2026-10-19 新增】05-真机与W15-20261019/
    ├── 真机环境/                    # ★ CANNLab 排障/启动器/启停 API/CDP 脚本
    ├── 真机验证工作流/              # ★ 16 条待验问题 + L1/R1 两组并行 + pipeline 演练
    ├── 平台结果/                    # ★ W15 五发二分 / W14 三发 / W13 19 发 / 台账 80 行
    ├── 事故与稳定性/                # WSL 崩溃事故报告
    └── 交接与快照/                  # 15 份桌面交接/快照
```

> ★ **最新状态（2026-10-14，第 14~16 轮；下方表格为 10-12 快照，已过时）**
> - **当前计榜版 = A2**（`versions/vA2-submitted-20261014/`）：**均分 73.32%**，pr 逐位 `[1.0,0.9336,0,1.0,0.9801,0,1.0,0.9453,0,1.0,0.9804,0]`（**tc0/3/6/9 已 Pass**）
> - **平台 testcase 形状已破解**：n = **16/15/64/50/256/200**（tc1/tc7=**64**、tc4/tc10=**50 batch3**、tc2/tc8=256 batch4、tc5/tc11=200 batch2）
> - **已排除**：真机浮点实现差异（**真机 ≡ x86 逐位**）· GM 分片越界（**taskRation=1，blkIdx 不翻倍**）· `DLAMCH_E` 阈值（平台不敏感）
> - **下一棒最优先**：让本地仿真支持**自定义输入矩阵**（病态/重复特征值/特殊结构），复跑 n=50/n=64 复现平台 1.99%
> - 详见 `02-资料/交接与快报/交接-20261014-第14至16轮.md`

## 二、当前状态快照（2026-10-12 上午）

| 维度 | 现状 |
|---|---|
| **题目** | eigh（实对称谱分解）· problem `6ab0ff0ab0477ec41e34ea53` · 预赛截止 2026-11-06 12:00 |
| **基线版本** | **v8 + 多核 host**（`versions/v8-multicore-restore/`）；src 已回滚至此（md5 `031fb341`） |
| **历史最优 pr** | **58.35%**，逐位 `[0.625,0.5042,0,0.7333,0.5268,0,0.6875,0.5511,0,0.6,0.4401,0]` —— 2026-10-12 已用 `6acc2dc0` **重新提交恢复**（M1-TF 探针曾把它覆盖为 48.6%） |
| **最新提交** | `6acc2dc0…`（08:45，恢复 58.35% ✓） |
| **Pass 进度** | **0/12 WA**。★★ **2026-10-12 定案（含当日修订）：符号由「算法约定」决定，精度只是次要扰动** —— |
| **已排除路径** | 换算法(QL) ✗ · 仅提精度(24→48bit) ✗ · 事后符号规范化(3条) ✗ · 输出布局转置 ✗ · **double 直接实现 ✗（AI Core 硬件禁）** · 官方/他人实数 eigh ✗（403/无）|
| **★ 真因与下一棒路线** | **M1/M1-TF 失败 = QL 约定 ≠ LAPACK `dsteqr`**（同一 `(d,e)` 上 LAPACK `dstev` vs 自研 NR-tqli 逐列反号 **53.2%**，λ 差仅 1e-14）⇒ 改用**严格 LAPACK `dsteqr` 约定**（QL/QR 选择 · `dlartg` c,s≥0 · `THRESH` 判据 · `LEND` 收缩），先本地校准"与 `numpy.linalg.eigh` 符号差 = 0"。<br>（原判"driver 决定（46%）"已推翻：那 46% 是 `scipy.linalg.eigh` **默认 driver=`evr`** 的假象；`ev`/`evd` 在 f64 下与 numpy 符号差 **0.0%**） |
| **自动接力** | ✅ 已装备：`eigh-autoloop.sh`（动态任务书 + 体积兜底判据；钩子 §10） |
| **性能位次（μs 制）** | C1 我们 0.85ms vs #1 0.95ms（同级）；**C2 我们 59ms vs #1 4.1ms（慢 ~14×）**；大矩阵 C3/C6/C9/C12 未跑（保护 return） |
| **平台战绩** | 12 次提交全 WA、0 RE（保护机制生效） |

## 三、活工作区指针（仍在原处，本库为归档快照）

| 资产 | 活路径（读写地） |
|---|---|
| WSL 工程 | `/home/wzh/go/cannjudge/eigh/` |
| 提交机器人 | `/mnt/c/Users/汪子恒/cannjudge-bot/` |
| 工作流 | `/home/wzh/go/cannjudge/workflow-v1/` |
| 开工钩子 | `/mnt/c/Users/汪子恒/Desktop/CANNJudge-工作流钩子.md` |
| 模型来源清单 | `02-资料/免费模型渠道/高性能模型来源总清单-20261011.md`（S1-S4 四级 13 类来源，实测盘点） |
| 本总库 | `/mnt/c/Users/汪子恒/Desktop/CANNJudge-总库/` |

> ⚠ **本库是归档，非活工作区**。改动仍发生在活工作区；改动后把新版本快照回填 `01-核心资产/eigh工程/versions/`，并在 `CHANGELOG.md` 追加一条。

## 三点五、★ 当前进度与主力交接（2026-10-12）

- **成绩**：0/12 Pass（全 WA），历史最优均值 **58.35%**。
- **卡点**：不是性能，是**特征向量符号（列方向）**与平台 golden 对不上。
- **已定位目标**：golden 的符号规范 = **LAPACK `dsytrd` + `dsteqr` + `dorgtr`**
  （实测 `scipy.linalg.eigh(A, driver='ev')` 与 `numpy.linalg.eigh(A)` 的 λ 差 **0.0**、列反号 **0/n**）。
- **三层进度**：①三对角化 ✅ 已对齐　②隐式 QL（`dsteqr`）✅ 已对齐（本地校准 **0/201**）　③**回溯（`dorgtr`）❌ 未对齐 ← 唯一缺口**
- ★ **主力已交接给 Claude Code（claude-haiku-5.5）**，任务书：
  **`02-资料/开发记录/交接-20261012-ClaudeCode.md`**（桌面同名副本 `CANNJudge-给ClaudeCode的交接-20261012.md`）
  —— 第一步：**在 Python 端把整链对齐到「与 numpy 反号 0/n」**（零额度），再移植 kernel 提交。

## 四、日常入口（四条命令）

```bash
# 提交前本地全绿
bash /home/wzh/go/cannjudge/eigh/submit/check_build.sh
# 提交（直连 API，绕过 Monaco）
bash /home/wzh/go/cannjudge/workflow-v1/scripts/submit.sh --dry   # 先干跑
# 读果
bash /home/wzh/go/cannjudge/workflow-v1/scripts/pull-results.sh 3
# 自动接力（无人值守时启用；--status 随时查、--stop 停）
bash /home/wzh/go/cannjudge/workflow-v1/scripts/eigh-autoloop.sh --status
bash /home/wzh/go/cannjudge/workflow-v1/scripts/eigh-autoloop.sh --install-daemon
```

## 五、归档说明与已知缺口（诚实标注）

- ~~/tmp 两个来源丢失~~ **已闭环**：归档时曾误判 `/tmp/eigh_sign_exp/` 与 `/tmp/ops-solver/` 丢失；2026-10-11 夜主会话验收时复核发现**两目录完好**，已全量补收（31 + 183 文件），`★来源缺失说明.md` 已删除。
- ~~平台提交存档仅 2 份~~ **已补齐 4 份**：`6acb1118`/`6acb12d5`/`6acb447a`(vR1)/`6acb49f1`(复现版)，均为 JSON + 4 源码文件；其余提交结果数据见 `workflow-v1/records/results-*.txt`。
- **大文件跳过**：`eigh工程/ref/cases/n512_b64_U_degenerate.npz`（62MB）、`n512_b64_L_random_garbage.npz`（31.5MB）超 2MB 阈值未收录（可从活工作区取）。
- 桌面 CANN/cannjudge 前缀文件**已全量兜底收录**（sweep 无遗漏）。
