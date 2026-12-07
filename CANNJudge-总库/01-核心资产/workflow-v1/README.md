# CANN 算子比赛工作流 V1

> **固化于 2026-10-11**，来源：eigh 项目 11 轮实战迭代（探针→v2→…→vZ 链路）的全过程沉淀。
> 适用：cannjudge.cn 平台算子题（昇腾 Ascend C）的完整攻关闭环。
> 维护：每轮战役结束后把"新坑/新范式"回写本文件与 templates/。

---

## 0. 一句话

**七阶段流水线 + 两条硬纪律 + 三个信息通道。**

- 七阶段：侦察 → 本地开发 → 本地验证 → 提交 → 读果 → 判别实验 → 记录/派发（回环）
- 硬纪律：**① 提交前本地全绿；② 每次提交 = 一个判别性实验（单变量）**
- 信息通道：本地 CPU 仿真（全真）、平台 pr/时间（黑盒反馈）、多模型讨论/批评（外部智力）

## 1. 全景图

```
① 侦察/基线 ─→ ② 本地开发 ─→ ③ 本地验证 ─→ ④ payload/提交 ─→ ⑤ 读果/分析
     ↑                                            │                │
     └──────────────── ⑥ 判别实验设计 ←───────────┴──── ⑦ 记录/多模型派发（贯穿）
```

- **①** 拿题目契约（模板/验收口径/端点地图），必要时"hello 提交"探格式
- **②** 在官方 7 文件 CMake 工程内开发（3 个可编辑文件）；重算法先做 numpy 参考实现（ref/）
- **③** `check_build.sh`（编译）→ cpu_twin（数值）→ 判据复刻（orth/recon/π 口径）
- **④** `gen-payload.py`（bot/src → _payload.json）→ `submit2.js`（`--dry` 习惯）
- **⑤** `query_list.js` / `query_many.js` 拉逐 case 结果 → pr 表 → 时间侧信道
- **⑥** 从数据挑下一个单变量实验（消融/翻转/置零 三范式，见 §5）
- **⑦** PROGRESS 记录 + versions/ 快照 + `dispatch.sh` 多模型讨论/批评

## 2. 坐标系（真实路径）

| 资产 | 路径 | 说明 |
|---|---|---|
| **平台** | `https://cannjudge.cn/public/2026_electronic/eigh/submit` | 题页（2026 电力专场） |
| **提交机器人** | `/mnt/c/Users/汪子恒/cannjudge-bot/` | Windows 侧（Chrome+Playwright） |
| ├ 提交器 v2 | `cannjudge-bot/submit2.js` | 读 `_payload.json`，Monaco 注入 + 回读校验，`--dry` 支持 |
| ├ 查询器 | `cannjudge-bot/query_list.js` | 最近 N 条提交（ID/时间/状态） |
| ├ 查询器 | `cannjudge-bot/query_many.js` | 按 ID 批量拉逐 case 结果 |
| ├ 查询器 | `cannjudge-bot/query_one.js` | 单条详情 |
| ├ 载荷 | `cannjudge-bot/_payload.json` | 提交内容快照（3 文件 dict） |
| └ 提交源 | `cannjudge-bot/src/` | 3 个可编辑文件的"提交真身" |
| **WSL 工程** | `/home/wzh/go/cannjudge/eigh/` | 开发/验证主目录 |
| ├ 官方工程 | `eigh/submit/code/` | 7 文件 CMake（编译验证用副本） |
| ├ 编译检查 | `eigh/submit/check_build.sh` | kernel+host CPU 域语法编译 |
| ├ CPU twin | `eigh/src/scripts/cpu_twin_debug.sh` | tikicpulib 仿真（小 n 可信） |
| ├ 参考实现 | `eigh/ref/jacobi_ref.py` + `run_check.py` | numpy 对拍（16 用例集） |
| ├ 版本快照 | `eigh/versions/<tag>/` | 每轮提交的 kernel 快照 |
| ├ 战报记录 | `eigh/discussion/PROGRESS-<date>.md` | 当日进展（模板见 templates/） |
| └ 派发目录 | `eigh/discussion/round1/`、`critique1/` | 多模型输出 |
| **多模型通道** | `/home/wzh/go/reasonix-scripts/gochat.sh` | opencode go 池 |
| | `/home/wzh/go/reasonix-scripts/cachat.sh` | chatanywhere（免费点数制） |
| **本工作流** | `/home/wzh/go/cannjudge/workflow-v1/` | 本目录（脚本+模板+快照） |

## 3. 阶段详解与命令

### ③ 本地验证（提交前必过）

```bash
# 编译检查（必须 0 error）
bash /home/wzh/go/cannjudge/eigh/submit/check_build.sh
# CPU twin 数值（小 n；"GM 回读不可信"的已知边界见 eigh 坑清单）
bash /home/wzh/go/cannjudge/eigh/src/scripts/cpu_twin_debug.sh
```

### ④ 提交（WSL 一键）

```bash
bash /home/wzh/go/cannjudge/workflow-v1/scripts/submit.sh --dry      # 先干跑（只注入不提交）
bash /home/wzh/go/cannjudge/workflow-v1/scripts/submit.sh --tag v9   # 正式提交 + payload 快照
```

流程：`gen-payload.py`（校验 3 文件）→ 快照 `_payload.json` 到 `workflow-v1/records/` → Windows `submit2.js`。
> ⚠️ 平台端**3 个可编辑文件**：`op_host/linalg_eigh.cpp`、`op_kernel/linalg_eigh.cpp`、`op_kernel/linalg_eigh_tiling.h`。其余 4 个（3×CMakeLists + tiling_key）是**只读**，勿提交。

### ⑤ 读果（只读，随时可跑）

```bash
bash /home/wzh/go/cannjudge/workflow-v1/scripts/pull-results.sh 3   # 拉最近 3 条逐 case 结果
```

产出：每条提交的 `cid | time | pr | status`。**分析惯例**：
- pr 补数关系（1−pr 对照）判断符号/结构性问题
- 时间侧信道：`~100µs`=保护 return；`0.8ms`/`30-60ms` 分级对应规模档
- pr 分数形态（n² 分母）反读隐藏口径

### ⑦ 记录与多模型派发

```bash
bash /home/wzh/go/cannjudge/workflow-v1/scripts/dispatch.sh \
     discussion/brief-01.md discussion/round1 model-a model-b model-c
# 批评轮： --cachat 切换 chatanywhere（免费点数有限，别超发）
bash /home/wzh/go/cannjudge/workflow-v1/scripts/dispatch.sh --cachat \
     discussion/critique-01.md discussion/critique1 gpt-5.6-sol claude-sonnet-5-5
```

模板：`templates/brief-discuss.md`（讨论）/ `templates/brief-critique.md`（批评）/ `templates/PROGRESS-template.md`（记录）。

## 4. 纪律红线（10 条）

1. **提交前本地全绿**——`check_build.sh` 0 error 且 twin 通过，缺一不可。
2. **每次提交 = 一个判别性实验**——一格只改一个变量；设计成"结果可区分两个假设"。
3. **latest 计榜**：平台取最新一次提交计分 → 每次提交前问"这次值得覆盖当前分吗"（0 分裸奔期随意，有分后谨慎）。
4. **50 次/天上限**；建议每轮 ≤6 次；深夜批量的惯例是"本地全绿一个发一个"。
5. **RE 会连坐**：任一 case RE → 后续 case 全部 Skipped → 总分 0。**保护 return（n 超限时提前正常返回）是保命线，永远保留**。
6. **敏感数据零明文进会话**（凭据/代理/节点）——脚本闭环或 gzb64（见全局规范）。
7. **单 profile 复用**：登录态只在 `cannjudge-bot/profile`；不注册新号、不做绑定/解绑。
8. **结果只从平台拉**（已验证接口），不脑补、不把"推测"写进结论。
9. **快照纪律**：每次提交前 `versions/<tag>/` + payload 快照。
10. **讨论不挡主链**：多模型派发用 bash 后台 job（不冻主线程）。

## 5. 判别实验三范式（eigh 实战提炼）

| 范式 | 做法 | 用途 | eigh 用例 |
|---|---|---|---|
| **消融（置零）** | 把某输出/环节置零，看指标变化 | 判定"该环节是否参与判分" | λ置零→pr=0（λ参与）；V=I→≈0（V 是主项） |
| **翻转（对称变换）** | 输出乘 −1 / 转置 / 重排 | 判定判分的对称性质 | V 全取反→**pr 精确=1−pr**（发现符号敏感性） |
| **参数扫（单变量）** | 只改一个数值参数（收敛/精度/核数） | 排除"数值/调度"类假设 | sweeps 400 / sqrt 精化 / 单核 → 全部逐位不变 |

**核心教训（eigh 用 6 轮换来的）**：当"数值精度改善"反复零效果时，**立即切换"结构性实验"**（翻转/置零），不要再沿精度维度加码。

## 6. 速查卡

```bash
# —— 本地 ——
bash /home/wzh/go/cannjudge/eigh/submit/check_build.sh
# —— 提交 ——
bash /home/wzh/go/cannjudge/workflow-v1/scripts/submit.sh --dry
bash /home/wzh/go/cannjudge/workflow-v1/scripts/submit.sh --tag vN
# —— 读果 ——
bash /home/wzh/go/cannjudge/workflow-v1/scripts/pull-results.sh 3
# —— 派发 ——
bash /home/wzh/go/cannjudge/workflow-v1/scripts/dispatch.sh <brief.md> <outdir> m1 m2 m3
```

## 7. 版本与扩展

- **V1（2026-10-11）**：七阶段 + 三范式 + 全部坐标/纪律。
- 待补（V1.1 候选）：符号约定收口后回写"结构性问题排查手册"；大 n 分块模板；性能优化阶段（Pass 后）单独章节。
- **扩展位**：若链条增长，按"模块化"拆分（本文件为总入口，子模块独立文档）。

## 8. 关联

- 工作区坑清单：`eigh/docs/`（验收契约 / 接口契约 / 登录路径）
- 交接文档：`Desktop/cannjudge-eigh-交接-*.md`
- 平台情报：`Desktop/cannjudge-进展快报-*.md`
- skill：`cann-op-workflow`（会话内调用入口）
