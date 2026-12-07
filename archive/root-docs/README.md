
> 队伍：**「U-Illll 的队伍」** · teamId `2108139935037054977`
>
> ⚠ **本文件是「十道题」级别的总览，赛事信息截至 2026-10-19 / 10-30。**
> **eigh 的现状一律以 [`cann-eigh-w27/AGENTS.md`](cann-eigh-w27/AGENTS.md) §0 / §0h 为准**
> （2026-11-06：**38.36 分、rank 5**），完整现状见 [`cann-eigh-w27/docs/W783-现状全面总结-20261105.md`](cann-eigh-w27/docs/W783-现状全面总结-20261105.md)。
> 本文件 §7.2 的评分公式、§7.3 的 `tbest`、§7.4 的榜面**都已被 11-05 的实测取代**（已在原处标注）。

---

## 0. 一句话

**昇腾 910B 上的 Ascend C 算子竞赛，10 道题，精度过关是入场券、速度决定分数；预赛 11-06 12:00 截止，决赛 11-15 广州线下。**

---

## 1. 赛事速览

| 项 | 内容 |
|---|---|
| 全名 | 昇腾AI行业创新大赛——2026 电力行业算子专场 |
| 主办 | 国家人工智能应用中试基地（能源·电力）、南方电网超高压、华为、GCC、杭州天宽 |
| 报名开始 | 2026-09-09 |
| **报名 / 预赛截止** | **2026-11-06 12:00**（北京时间） |
| **决赛** | 2026-11-15（广州线下，当场颁奖） |
| 技术栈 | **CANN 社区版 9.0.0** · Ascend 910B |
| 组队 | **1–3 人**，一人只能进一队 |
| 提交限额 | **每天 ≤50 次**；**最新一次成绩计榜**（不是取最高） |
| 判题口径 | 精度达标（硬门禁）+ 性能耗时排序 |
| 奖金 | 总池 ¥210,000：预赛每题前三 5k/3k/2k（10 题）；决赛 2w/1.5w/1w |
| 义务 | 获奖须开源代码 + 发经验博文；赛后做**泛化性验收**（查特化 hack） |
| 当前规模 | 报名 **435 人 / 370 队**（2026-10-19） |

**官方入口**

| 用途 | 地址 |
|---|---|
| 赛事主页（以此为准） | https://cann-elec.gccorg.com/ |
| 报名 / 团队管理 | https://competition.gitcode.com/competition/2097551679805423618 |
| 判题平台 | https://cannjudge.cn/public/2026_electronic |
| 算力申请 | 邮件 `zhouyicheng@gccorg.com`（每队累计 ≤3 次） |

---

## 2. 三条硬红线（不遵守 = 分数不计 / 取消资格）

1. **账号链路必须一致**：报名用 AtomGit（GitCode）账号 → 判题平台也用**同一个 AtomGit 账号**第三方登录。
   - ❌ 用华为账号登录 cannjudge = 提交能跑、分数也有，但**不计入赛事成绩**。
2. **一人一队**：多账号参加多队 ⇒ 直接取消相关队伍资格。
3. **最新提交覆盖制**：一次坏提交（含编译错误）会把好成绩顶掉。**提交前必须本地编译 + 数值验证**。

---

## 3. 新人加入流程（4 步）

### 第 1 步 · 准备 AtomGit 账号
- https://gitcode.com → 手机号注册（已有直接登录）
- 记下用户名；建议绑邮箱
- ⚠️ 已用华为账号注册过 cannjudge 的，不要再拿它报名

### 第 2 步 · 通过邀请链接入队
```
https://competition.gitcode.com/competition/2097551679805423618/intro?teamId=2108139935037054977
```
- 确保已登录第 1 步账号 → 按引导完成报名 → 自动加入团队
- 到 **团队管理页** 确认：队名「U-Illll 的队伍」、成员列表里出现自己
- 链接打不开 → 让队长在团队管理页重新复制（带 `teamId`，可重复生成）；或换无痕窗口

### 第 3 步 · 同一账号登录判题平台（最关键）
1. https://cannjudge.cn/public/2026_electronic
2. 登录方式**必须选「AtomGit」**（不是华为账号、不是手机号）
3. 已有旧会话 → 先退出再登
4. 比赛页点「刷新报名状态」→ 显示 **「已报名」**
5. 自检 https://cannjudge.cn/home#/me/settings → 绑定区「GitCode」= **已绑定**

### 第 4 步 · 验收清单
- [ ] AtomGit 可登录，用户名记下
- [ ] 邀请链接完成报名
- [ ] 团队管理页能看到自己
- [ ] cannjudge 用 AtomGit 登录成功
- [ ] 比赛页显示「已报名」
- [ ] 账号设置「GitCode」= 已绑定
- [ ] 任一赛题页能看到「提交代码」入口
- [ ] 已进赛事官方群（主页扫码）

> 队伍上限 3 人。需要扩容时由队长在团队管理页重新生成邀请链接。

---

## 4. 代码仓库与协作

**仓库：`U-Illll/cann-eigh`（private）** — 团队代码 + 归档

```
https://github.com/U-Illll/cann-eigh
```

结构（线上）：

```
eigh/                 # eigh 算子：variants/（全部变体，每个带 NOTE.md+RESULT.md）/ docs / tools
                      #   当前提交包 = variants/w502-n16mad/（12/12，榜面 31.03）
lstsq/                # lstsq 算子：submit / probe / notes / trial-ledger.jsonl
cannlab-真机/         # 真机通道结论 / 问题清单 / 上机实况 / cdp-scripts
docs/                 # 判分情报：十题目标与评分反推 / 外部账号复用经验 / W20-W21
workflows/            # verimode3 10agent / explore-tree / gemini4-real-machine
README.md
```

- 权限：**Write（可 push）**。接受邀请：登录后打开 `https://github.com/U-Illll/cann-eigh/invitations`
- 未接受邀请前 clone 会 404（private 仓库正常现象）
- 已有协作者（按 2026-10-19 状态）：`KawitD`、`wwwwilliam-newaccount`（已接受）、`7icence1Z`（待接受）、`Asheep233`（待接受）
- 协作约定：`main` 稳定，改动走 `feat/<topic>` + PR；**提交前自查无凭据**：
  ```bash
  grep -rE 'sk-[A-Za-z0-9]{16,}|ghp_|cannjudge_auth' .   # 必须为空
  ```

---

## 5 资料总库结构
```
CANNJudge-总库/
├─ 00-规范与钩子/     工作规范.md（5 条纪律）/ 工作流钩子.md / 错误与教训.md
├─ 01-核心资产/       eigh工程（+versions 版快照）/ lstsq工程 / 提交机器人 / 平台存档
├─ 02-资料/           入队指南 / 侦察与情报 / 10题目标与评分反推 / 交接与快报
├─ 03-性能设计/       性能设计方法集.md（M1–M21）
├─ 04-历史存档/
├─ 05-真机与W15-20261019/  真机环境 / 平台结果 / 事故与稳定性
├─ README.md          总索引
└─ CHANGELOG.md       时间倒序
```

---

## 6. 判题平台 API 端点（实测）

> 判据法：**403 = 端点存在但权限不足；404 = 不存在**。
> 基础域：`https://cannjudge.cn`

### 6.1 公开（无需登录）★ 情报金矿
| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/problems/{id}` | 题面（描述/约束/禁止事项） |
| GET | `/api/problems/name/{name}?contestId={cid}` | 按名取题 |
| GET | `/api/problems/{id}/template` | **官方空工程**（7 文件全文，含 content） |
| GET | `/api/problems/{id}/package` | 题目包 ZIP |
| GET | `/api/problems/{id}/ranking?page=&size=` | **排行榜**：逐 case `time` / `precision_ratio` / `status` + 顶层 `testcases[]`（含 `tbest`） |
| GET | `/api/groups/public` | 公开分组 |
| GET | `/api/groups/name/{name}` | 按名取分组 |
| GET | `/api/contests/group/{gid}` | 分组下全部赛事 |
| GET | `/api/users/captcha` | 登录验证码 |

### 6.2 需登录 🔑
| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/users/login` | 登录（GitCode OAuth 用户**无原生密码**，此路走不通） |
| POST | `/api/submissions/submit` | **提交**（4 份源码文本） |
| GET | `/api/submissions/{sid}` | 单提交详情（看他人 → 403 `无权查看他人的提交记录`） |
| GET | `/api/submissions/user/<24hex _id>?withCount=1&skip=0&limit=20&order=desc&strict=1` | 我的提交列表 |
| GET | `/api/users/me/<数字 ID>` | 我的资料（注意用 `user.ID`，非 24hex） |
| POST | `/api/submissions/global/list` | 全局列表（401 / 403，拿不到） |

### 6.3 已废弃 / 被拒
| 路径 | 结果 |
|---|---|
| `GET /api/submissions/problem/{id}/latest` | **404**（旧 CLI 的 `get_rankings()` 已失效，正解用 `/ranking`） |
| `GET /api/problems/{id}/testcases` | **403**（nginx 层） |
| `GET /api/teams/{id}` · `/api/teams/name/{name}` | **404**（端点不存在） |

### 6.4 前端路由（`/app.js` 反查）
```
/public/{contest}/{problem}   /ranking   /submit   /submission/{sid}
/me/submissions               /admin/judge          /admin/submissions
```

### 6.5 提交报文（网页/机器人形态）
```json
{
  "problemId": "6ab0ff0ab0477ec41e34ea53",
  "userId":    "<24hex 用户 _id>",
  "tiling_h":     "<op_kernel/linalg_eigh_tiling.h 源码>",
  "tiling_key_h": "<op_kernel/tiling_key_linalg_eigh.h 源码>",
  "host_cpp":     "<op_host/linalg_eigh.cpp 源码>",
  "kernel_cpp":   "<op_kernel/linalg_eigh.cpp 源码>"
}
```

### 6.6 十题 problem_id
| 题 | id |
|---|---|
| swiglu | `6ab0f890b0477ec41e3146a7` |
| treelinemindistance | `6ab0f969b0477ec41e31c112` |
| firecandidatedecodefusion | `6ab0fb08b0477ec41e32a670` |
| safetybeltviolationgeometry | `6ab0fd36b0477ec41e33e401` |
| splineconv | `6ab0fdcab0477ec41e342fc6` |
| det | `6ab0fe98b0477ec41e34a06e` |
| **eigh** | `6ab0ff0ab0477ec41e34ea53`（**v1 旧题**；现行提交题面是 `eigh__v2`，problemId **`6ae1a7d01dac5d235b315a19`**） |
| **lstsq** | `6ab0ff69b0477ec41e3515bc` |
| pinv | `6ab10035b0477ec41e358e1a` |
| solve | `6ab10091b0477ec41e35b5cc` |

---

## 7. 十题格局与评分机制

### 7.1 榜单快照（2026-10-19，公开 ranking）
| 题 | 提交数 | rank1 分 | rank1 均时 |
|---|---|---|---|
| swiglu | — | 80.96 | 7.9 ms |
| treeline | — | 81.55 | 78.1 ms |
| firecand | — | 90.06 | 8.0 ms |
| safetybelt | — | 92.59 | 1.5 ms |
| splineconv | — | 90.02 | 2.0 ms |
| det | — | 93.44 | 29.7 ms |
| **eigh** | **77** | **95.46** | **1939.6 ms** |
| **lstsq** | **80** | **75.18** | **121.5 ms** |
| pinv | — | 98.19 | 81.5 ms |
| solve | — | 98.13 | 86.6 ms |

### 7.2 评分机制（★ **2026-11-05 已反解验证，本节旧公式作废**）

**✅ 正确的公式（唯一对上过账的一套）：**
```
score_i = 100 / (1 + ln(t_i / tbest_i) / ln(1.5))        # ln 1.5 = 0.405465
总分    = (1/12) · Σ score_i                              # 12 格**算术平均**，单格封顶 100
```
验证：出货包 12 格分数和 **461.114** ÷ 12 = **38.426 ⇒ 38.43**，与 `GET /ranking` 的 `score` 一致到 0.01。（同一份包第二次提交 Σ **460.275** ÷ 12 = **38.356 ⇒ 38.36**，即榜面现值；`tbest` 已下移，故同包分数会小幅回落。）
详见 `cann-eigh-w27/AGENTS.md` §0h.1。

> ⛔ **本小节原写的 `分数 = 100 × mean(min(1, tbest_i/我们_i))` 是错的**（那是"线性比例、封顶 1"模型）。
> 它给出的推论也全错：**慢 2 倍不是 4.17 分，而是 `100/(1+ln2/ln1.5) = 36.9 分`**；
> 而且正因为单格有 100 分上限，**边际价值取决于「离 100 还剩多少」，不取决于 ratio**
> ⇒ 原文那句「**优化小 n 的性价比是大 n 的 100 倍以上**」方向对但结论反了：
> 真正最不值得打的是 **ratio 最低的 n=200/256**（它们已经拿到 12.6 / 9.4 分），
> 而 n=64（ratio 0.73）已经拿到 66.3 分、只剩 +77.4 的空间。**按「余量」排，不按 ratio 排。**
> 原文「反算比分真值高约 16%」这个偏差，正是用错公式的症状，不是平台的问题。

- `tbest_i` = 全站历史最佳单 case **墙钟**，单位 **µs**（不是 ms），**包含我们自己提交出来的最好成绩** ⇒ 打平即 100 分
- 「我们现在几分」只认 `GET /ranking` 的 `score` 字段；**任何自乘常数（`7.21667×Σ`、`86.6/12×Σ`）一律作废**
- **12 格权重相同**：n=15 的一格与 n=256 的一格同价 ⇒ 这是「打小 n 更值」的真正原因，与线性模型无关
- ⚠ 下面这段 log 拟合是 **v1 旧题 `eigh`** 时代从公开榜反推的，**不适用于 `eigh__v2`**：
  ```
  eigh  : score ≈ -32.55 · log10(t_ms) + 171.70
  lstsq : score ≈ -18.04 · log10(t_ms) +  81.66
  ```

### 7.3 `eigh__v2` 的 12 个 testcase 与 `tbest`（**2026-11-05 19:3x 实读**，µs）

★ **标签校正（纪律 25）**：`tc01`/`tc07` 是 **n=16**、`tc04`/`tc10` 是 **n=15**
（判分分母 `D=batch·n²` 反解：`D=256=16²` / `D=225=15²`）。**旧版这张表把这两个写反了。**
判题顺序 = `[16, 64, 256, 15, 50, 200, 16, 64, 256, 15, 50, 200]`，**与本地 `run.py` 的 CASES 标号相反**。

| tc | n | `tbest` | tc | n | `tbest` |
|---|---:|---:|---|---:|---:|
| tc01 | **16** | 30.68 | tc07 | **16** | 30.50 |
| tc02 | 64 | 144.35 | tc08 | 64 | 140.13 |
| tc03 | 256 | 1 040.63 | tc09 | 256 | 1 044.54 |
| tc04 | **15** | 29.12 | tc10 | **15** | 29.00 |
| tc05 | 50 | 106.85 | tc11 | 50 | 106.67 |
| tc06 | 200 | 752.51 | tc12 | 200 | 757.99 |

> 对比 10-30 那张旧表（n=15 40.7 → 现在 29.1，**四天掉了 28%**）—— `tbest` 是跑步机。

> ⚠ **`tbest` 每天都在往下掉**（2026-10-30 一天里 n=15 就从 41.80 掉到 40.7、n=50 从 143.47 掉到 138.7）。
> 同一份代码放几天，榜面分数会自己衰减 ⇒ **跨日分数不可比，只能比「我们自己的用时」**。

### 7.4 我们的位置（★ **2026-11-06 11:06 实读**，`GET /api/ranking.php`）
| 名次 | 队 | 榜面 score |
|---|---|---|
| 1 | 尼古 | **87.35** |
| 2 | 只想放假 | **78.55** |
| 3 | 天才交易员久留美 | **59.95** |
| 4 | 南工喵喵 | **58.63** |
| **5（我们）** | **U-Illll 的队伍** | **38.36** |
| 6 | All in AI | 28.49 |

- **距第 4 = +20.27 分、距第 3 = +21.59 分。**
- **进前三的真实算术（11-06 用平台真值重算，见 `docs/W795` §6）**：需 Σ = 652.80，当前 460.28，**差 +192.52**。
  各形状组「全部打满（t = tbest）」的上限：**n≤16 打满 → 56.77 分（唯一能单路径充分的组，需 1.63–1.68×）**；
  n=50/64 打满 → 51.83 分（**完美也不够**）；n≥200 需 **19.0–49.6×（不可行）**。
  n≤16 的硬地板 = `入口+启动地板 12.1 µs` + `M1DSmallQL 19.8 µs` = **31.9 µs**，而目标 35.7 µs 只剩 3.8 µs
  安置现为 26.6 µs 的其余全部工作 ⇒ **这是算术问题，不是优化问题**。
- ⚠ **名次下滑 ≠ 我们变慢**：11-05 我们 rank 4，11-06 变 rank 5，是别人涨上去把我们挤下去的。
  **看到掉名次先 diff 榜面，别急着回滚或补交。**
- ⚠ `score.py` 那类"用公开 `tbest` 反算"的数字会系统性**高估**（那是用错公式的症状）。
  **写"我们现在几分"只能引用 `/ranking` 的 `score` 字段。**
- 泛化性验收：赛后用新用例跑，**严禁针对评测用例特化**

---

## 8. 算出力：三条通道

| 通道 | 说明 | 入口 |
|---|---|---|
| ① 云端 910B（官方） | 邮件申请，每队 ≤3 次 | `zhouyicheng@gccorg.com` |
| ② **CANNLab（免费）** | GitCode 上的免费算力：A2/910B，**100 卡时/人**；CANN 在 `/home/developer/Ascend` | `Desktop/CANNLab-接入操作手册-20261016.md` |
| ③ 本地 CPU 仿真 | x86 上跑 AscendC CPU 模式，**n≤128 可靠**；n>128 因 tikicpulib 多进程共享 GM 不可信 | `source $CANN/set_env.sh` + `run_sim.sh <n> <batch> <uplo> <cores>` |

**本地编译/验证**
```bash
source /home/wzh/go/ascend/cann/set_env.sh
A=/home/wzh/go/ascend/cann-9.0.0
# host 语法门
g++ -fsyntax-only -std=c++17 -I$A/x86_64-linux/include -I$A/include \
    -I$A/x86_64-linux/include/ascendc/host_api submit/code/op_host/linalg_eigh.cpp
# CPU 仿真（产物落 /tmp）
bash eigh/proto/sim/run_sim.sh 128 1 L 1
```

---

## 9. 提交链路与工具

| 方式 | 坐标 | 备注 |
|---|---|---|
| **网页提交（正解）** | 题目页 → 「提交代码」→ 上传工程目录 | GitCode OAuth 用户唯一可用路径 |
| 官方 CLI | `eigh/tools/cannjudge-submit/cannjudge_cli.py` | `login` 需 email+password，OAuth 用户**结构性走不通** |
| 提交机器人（CDP） | `C:\Users\汪子恒\cannjudge-bot\cdp_submit.js` | Node + 真 Chrome，走真实 TLS 指纹 |
| 轮询/查询 | `cannjudge-bot\query_*.js`、`poll_sub.js` | 读 `/api/submissions/{sid}` |
| 榜单探针 | `eigh/tools/rank_probe.py` | 10 题排名总览 |
| 提交闸门 | `eigh/tools/submit_gate.sh` | 编译/数值检查后再放行 |

---

## 10. 纪律与群规

**技术纪律**
1. 先 Pass 后性能：精度是门禁，性能才是分数。
2. **每版必留备份 + CHANGELOG**（`versions/vA2-…`），坏提交覆盖后能回滚。
3. **单变量实验**：一次只改一处，否则归因不了。
4. 提交串行：同一时间只允许一个写者（flock + 间隔 + 幂等）。
5. 数据汇报三对齐：题目 / 版本 / 用例；带 md5 与提交 id。

**群规**
- 技术问题放群里，**凭据/ cookie / token / 账号口令一律不进群、不进截图**。
- 贴提交结果请带：`problemId` + 版本号 + `submissionId` + 12 case 的 `pr/time`。
- 不讨论、不尝试任何**越权/绕过**平台权限的做法（法律与封号风险）。
- 不针对评测用例特化；赛后泛化验收会查。
- 提交前必须本地编译 + 数值验证；**最新提交覆盖制**下，坏提交会毁掉当前最好成绩。

---

## 11. 资料索引（按需读）

**新人必读**
- `CANNJudge-总库/02-资料/入队指南/CANNJudge-入队指南-20261019.md` — 报名入队全流程
- `CANNJudge-总库/02-资料/10题目标与评分反推-20261019.md` — 十题全景 + 拟合公式 + 差距量化
- `CANNJudge-总库/00-规范与钩子/工作规范.md` — 5 条钦定纪律

**做题**
- `cannjudge/eigh/docs/验收契约-官方公开情报.md` — 9/12 testcase + tbest + precision_ratio 分布
- `cannjudge/eigh/docs/接口契约-官方eigh骨架.md` — 权威接口定义（输入/输出/Attr/dtype）
- `cannjudge/eigh/docs/架构契约-官方原型.md`、`性能画像-原型.md`
- `CANNJudge-总库/03-性能设计/性能设计方法集.md` — M1–M21 方法集
- `CANNJudge-总库/02-资料/侦察与情报/README.md` — 竞争格局与战略评估

**上机**
- `Desktop/CANNLab-接入操作手册-20261016.md` — 免费算力上机
- `CANNJudge-总库/05-真机与W15-20261019/` — 真机环境、平台结果、问题清单
- `cann-eigh/cannlab-真机/cdp-scripts/` — 浏览器通道脚本

**历史与复用**
- `CANNJudge-总库/02-资料/交接与快报/` — 历次交接快报
- `cann-eigh/docs/CANNJudge-外部账号-复用经验-20261019.md` — 8 条工程经验（扁平函数/静态 Tensor/显式 DMA 等）

---

