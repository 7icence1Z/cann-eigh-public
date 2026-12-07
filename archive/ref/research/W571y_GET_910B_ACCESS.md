# W571y：怎么拿到一次 Ascend 910B 运行权

**产出日期**：2026-11-04（所有 URL 的访问日期均为 2026-11-04，除非另注）
**本机约束**：Windows，`D:` 余 **14.2 GB**，无 NPU、无 CANN、无 WSL、无 Docker
**纪律**：时间一律用「**拍 / cycle**」或**源列自带的原始单位**（源列名里含 `us` 字样时照抄列名，但operative 数字一律折成拍）；单一来源的结论一律写成「**假设**」；查不到就写 `[查不到]`。

> ⚠️ 本文**不**建议、也**未**执行任何把 kernel 源搬到第三方机器的动作。「租卡跑我方 kernel」在 §4/§7 只作为**待决策选项**列出，理由见 §7.4。

---

## §0 七行摘要

1. **不需要自有 NPU 就能拿到真机 `scalar_wait_time` 的路径 = `有`（有条件）**。最可行两条：**①** 直接读 `chiro2001/deepseek-v4.1-flash-ascend910B` **已入库的 7 份 `PipeUtilization.csv`**（零成本、本机可读、字段齐全，但**不是我方 kernel**）；**②** 在 AutoDL 租 **`910B2`**（ARM/鲲鹏920）按小时，一条 `msprof op --aic-metrics=PipeUtilization` 就能拿到**我方 kernel 自己的** 5 个字段。
2. **本机（Windows，`D:` 余 14.2 GB，无 WSL/Docker）可执行的 = 只有 ①**。`cannsim` 路线**本机根本不可执行**（安装器是 Linux `bash` + `.run`），而且**即便有 Linux 也拿不到 910B 的数**——`cannsim` **只模拟 `Ascend950` / `Ascend960`**（§1.3），根本没有 910B 模型。
3. **成本估计**：路线 ① = **¥0 / 0 分钟**（读 HTTP 文本）；路线 ② = **1 张 `910B2` × 1~2 小时**，但**按小时单价 `[查不到]`**（AutoDL 市场页与价格页都是 JS 渲染，抓不到数字；第三方 `anygpu.cn` 的小时价在源 HTML 里被打码成 `锟?`）。可核实的只有**月租**：`910B2` ¥13,200/月（会员价）/ ¥15,000/月（非会员）。
4. **`Cryspia/cann-api-explorer` 的「免卡方案」不能用于本题**：它**能做**免卡仿真，但仿的是 **`Ascend950PR_9599`**，产出是「指令数 + CAModel 估算执行时间」，**结构上没有 `scalar_wait_time` / `vector_stall_time` 这两个字段**，也没有任何三对角/EVD/QR 类算子。
5. **`cannjudge.cn` 没有在线调试/自测入口**：反编译 `/app.js` 只找到 7 个 API 路由（提交列表、用户、报名刷新、题目列表、提交统计），`/api/run`、`/api/compile`、`/api/debug`、`/api/env`、`/api/test` **全部 404**，bundle 里 `自测/调试/debug/notebook/sandbox` 命中数 **= 0**。
6. **`310P`/`910A`/`790` 不能替代**：**`310P` 与 `910B` 之间 `V_S` 单价的公开比例关系 = `[查不到]`**。能查到的跨型号数字全是 **Cube 算力**（FP16 TFLOPS），与 scalar 流水线吞吐**不是同一个量**，**不能**用来标定。
7. **判决**：**本机能拿到硬数字的唯一动作是路线 ①**，而且它是**真 910B、真 1.8 GHz、真 `PipeUtilization.csv` + `ResourceConflictRatio.csv`**——§6 已把 7 次采集 × 13 个量、逐块全部汇总成表。其中两条结论**直接约束我们的定价模型**：(a) `scalar_wait_time` 实测横跨 **337 ~ 21,497 拍（64×）**，**不存在常数单价**；(b) **抢占总比实测只有 0.17%~1.18%**（最坏 block 3.99%），且 `vec_mte_cflt` **恒为 0**——任何把它算到 10% 量级的模型都错一个数量级。**「我方 kernel 自己的 5 个字段」这件事本机=无解**，只能靠路线 ②，而它需要一次「愿不愿意把 kernel 源放到第三方机器」的决策，**属于父级权限，不在本 agent 授权内**。

---

## §1 `Cryspia/cann-api-explorer` 方案的核实

### 1.1 仓库确实存在，但证据强度很低

| 项 | 值 | 来源 |
|---|---|---|
| 全名 | `Cryspia/cann-api-explorer` | `gh api`，2026-11-04 `[代码]` |
| 描述 | "Minimal runnable Ascend C (CANN) operator examples on cannsim card-free (no-NPU) CAModel simulation" | 同上 |
| 体积 | **840 KB** | 同上 |
| star | **0** | 同上 |
| 默认分支 / 最后 push | `main` / **2026-06-16T03:30:10Z** | 同上 |
| 仓库 URL | <https://github.com/Cryspia/cann-api-explorer> | — |

⚠️ 「**已验证的免卡方案**」这个表述**没有独立第三方复核**：0 star、单作者、无 issue 讨论。本文只按「**假设作者所述为真**」处理其自述结果，但**它仿真的是哪颗芯片**这一点是**代码级确证的**（见 §1.3），不是猜测。

### 1.2 安装流程（`install.sh` 逐行读取所得）

`install.sh`（21,657 B）的实际步骤，与 README 描述一致：

| 步 | 动作 | 行号 |
|---|---|---|
| 1 | 下载 CANN 完整包 `Ascend-cann_9.1.0-beta.1_linux-${ARCH}.run` | L47–L119 |
| 2 | 下载 miniforge3 安装器 | L56 |
| 3 | 建独立 conda env（默认名 `cannsim`） | L58 |
| 4 | **仅装 toolkit**：`bash "$CANN_RUN" --full --whitelist=toolkit --install-path=... --quiet` | L197 |
| 5 | 从 toolkit 里找 `cannsim-*.whl` 并装进该 env：`find <toolkit>/<ver>/<arch>-linux/simulator/bin/cannsim-*.whl` | L249–L263 |
| 6 | 冒烟测试 + 用 `vector/add` 真编译一个 AscendC kernel 跑 CAModel | L323–L419 |

- **确实是 toolkit-only、不装 NPU driver**（`--whitelist=toolkit`）——这一点描述**准确**。
- **宿主要求**：Linux **aarch64 / x86_64**；自动 `apt` 装 `libnuma1/libgomp1/libssl-dev`，**假定 Debian/Ubuntu 系**。
- 环境开关：`ARCH`、`ENV_NAME`、`PY_VER`、`MINIFORGE_DIR`、`SKIP_REAL_SIM=1`、`RUN_ALL=1`。

### 1.3 ⛔ 致命点：`cannsim` **只支持 Ascend950 / Ascend960**

`install.sh` L62–L65 原文（**代码级确证**）：

```
# Default simulation chip used for testing (cannsim currently only supports Ascend950 / Ascend960)
TEST_SOC_OVERRIDE="${TEST_SOC:-}"
TEST_SOC="${TEST_SOC:-Ascend960}"
```

`soc_to_model()`（L218–L220）映射表只有：

```
Ascend950) echo "Ascend950PR_9599" ;;
```

`auto_pick_soc()`（L235–L241）也只遍历 `Ascend960 Ascend950`。

`README.md` L59 自述：build SOC = `Ascend950PR_9599`，simulation SOC = `Ascend950`。

⇒ **`cannsim` 里没有 910B 的 CAModel 模型**。任务书里「pure card-free simulation … CANN 9.1.0-beta.1」是**真的**，但它**仿的是 Ascend950（下一代），不是 910B**。`Ascend950` 与 `Ascend910B` 是**不同代、不同微架构**，`V_S` 语义、拍数、队列深度都没有任何理由相同。

### 1.4 CANN 9.1.0-beta.1 的下载地址与体积（**本机实测**）

地址（`install.sh` L47，官方华为云 OBS）：

```
https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.1.T1/Ascend-cann_9.1.0-beta.1_linux-${ARCH}.run
```

`curl -sIL` 实测（2026-11-04）：

| 包 | Content-Length | 折算 |
|---|---:|---:|
| `..._linux-x86_64.run` | **1,902,219,538 B** | **1.77 GiB** |
| `..._linux-aarch64.run` | **1,905,844,678 B** | **1.78 GiB** |

- **HTTP 200，可直接下**（无需登录、无需 token）——`[官方]` 对象存储直链。
- **装得下吗？** 下载 1.77 GiB 本身对 `D:` 的 14.2 GB **绰绰有余**。但：
  - **解包后体积未知** → `[查不到]`（我没装，无法测）；按 CANN 完整 toolkit 的一般规律，解包通常是包体的 2~3 倍，**估计 4~6 GiB**（`[假设]`，未核实）。
  - **但这个问题在本机是伪问题**：安装器是 Linux `bash` + `.run`（`#!/bin/bash`，调 `apt`），**Windows 上跑不起来**，没有 WSL/Docker 就没有 Linux。⇒ **本机磁盘不是瓶颈，OS 才是**。

### 1.5 `cannsim` 到底能产出什么

`reports/PERF.md` L5–L9 原文（作者自述，`[代码]`）：

> Data source: the `record.log` of 172 units run under cannsim/CAModel cardless simulation, taking two **deterministic hardware metrics**:
> - **Instruction count** (`Total number of instruction executions`)
> - **Time ns** (`Execution time (ns)`): the **hardware execution time estimate computed** by CAModel via instruction-level simulation.
>
> … (The Cycles table at line 94 of `record.log` is cannsim's built-in **typical-operator reference baselines** for FA/Matmul etc., **not** the results of this project's units, and is not used.)

⇒ 产出**只有两列**：**指令条数** + **CAModel 估算的执行时间**。

**能不能给我们要的 5 个字段？不能。**

| 我方需要的字段 | `cannsim` 有无 | 依据 |
|---|---|---|
| `ai*_scalar_wait_time` | ❌ **无此字段** | 产出只有 2 列（L5–L9） |
| `ai*_scalar_vector_stall_time` | ❌ 无 | 同上 |
| `ai*_scalar_wait_ib_time` | ❌ 无 | 同上 |
| `ai*_scalar_single_time` | ❌ 无 | 同上 |
| `ai*_scalar_dual_time` | ❌ 无 | 同上 |
| 管道占用率 / 抢占总比（`PipeUtilization`/`ResourceConflictRatio`） | ❌ 无 | 同上；`cannprof` 只做 `--help` 冒烟（L376–L380），全仓无 `--aic-metrics` 用法 |

⚠️ 另有一个**必须记住的陷阱**：`PERF.md` 明说 `record.log` 里有一张 **"Cycles" 表**，但那是 **cannsim 内置的典型算子参考基线**，**不是被测单元的实测**。任何从那张表读出来的「拍数」都是**别人的**，不是我们 kernel 的。

与 `W571y_SIM_WAIT_TIME_FEASIBILITY.md` §1.2（"仿真模式**结构性地拿不到** `ai*_scalar_wait_time`"）**完全一致**，且这里给出了**第二个独立佐证**：一个**第三方**用 `cannsim` 跑满 172 个算子，产出里**确实没有**这些字段。

### 1.6 那 172 个算子的总表：**没有三对角/EVD/QR 类算子**

`reports/INDEX.md`（24,038 B）：`Auto-generated by harness/aggregate.py on host arch aarch64. 172 units, 172 passed.`
表头：`Status | API | Category | arity | dtype | Instr count | Time(ns) | Result | Doc`，共 **174 行**（172 数据行 + 2 表头/分隔）。

**分类分布**（`PERF.md` per-category averages 表）：

| Category | Units | Avg instr | Avg ns |
|---|---:|---:|---:|
| scalar | 1 | 204 | 1594 |
| vector | 73 | 9425 | 3549 |
| highlevel | 94 | 14394 | 4204 |
| sync | 2 | 7018 | 8192 |
| cube | 1 | 5245 | 9539 |
| datacopy | 1 | 19006 | 5858 |
| **合计** | **172** | | |

**覆盖范围**（README L31–L40 原文梳理）：binary / scalar / unary / cast / reduce / activation+math / 高层归一层（RmsNorm、LayerNorm、GroupNorm、DeepNorm、BatchNorm、Pad）/ SoftMax / Broadcast / 多核同步（SyncAll、IBSet/IBWait）/ TopK / 若干数据重排与 reduce 粒度变体。

**对 `tridiag | QR | eig | evd | householder | givens | jacobi | svd | cholesky | lu` 做整表正则检索，命中 0 行**（命中的全是 `FasterGelu` / `ReGlu` / `LeakyRelu` / `Rsqrt` / `Sqrt` 之类的**子串误命中**）。
⇒ **这张表里没有任何小规模三对角化 / EVD / QR / Householder / Givens / Jacobi 类算子**。距我们的需求最近的只有 `Matmul`（cube，5245 instr / 9539.39）和 `DataCopy`（19006 / 5858.18）。

**它给的「时间」是什么口径**：`Execution time (ns)` = **CAModel 指令级仿真估算值**，在 **Ascend950** 上，**确定性**（作者称跨 aarch64/x86_64 两台机器重跑，指令数差 ~1 条）。
⇒ 是**模型估算**，不是**上板实测**；不是 910B；不是拍；**不能进入我们的价格表**。

**一个可以直接引用的旁证**：`ScalarCast` = **204 instr / 1594**（此处 `1594` 的单位是**该源表自己的列名 `Time(ns)`**，属引用原文单位，**不是**我方单位、也无从折成 910B 的拍），是全表最省的单元之一。若把这一档约 1594 视作 Ascend950 CAModel 的「固定开销地板」，则**任何** kernel 的估算时间都被这个地板抬高——这进一步说明它**不能用**来做拍级定价。

### 1.7 §1 判决

| 问题 | 答复 |
|---|---|
| 流程是否真实、可复现？ | **是**（代码完整、CANN 直链可下、172 个单元有产出） |
| 装得下吗（`D:` 14.2 GB）？ | 下载 **1.77 GiB 没问题**；解包后 `[查不到]`（估计 4~6 GiB，`[假设]`） |
| **本机跑得起来吗？** | **不能**。Linux-only `bash` + `.run`，本机无 WSL/Docker |
| **跑起来能得到 910B 的 `scalar_wait_time` 吗？** | **不能，双杀**：① 只模拟 `Ascend950/960`；② 产出里没这个字段 |
| 能替代 §6 吗？ | **不能**，信息量 = 0（对本题而言） |

---

## §2 华为云 / 昇腾云免费额度的现实可及性

| 想找的东西 | 结论 | 依据 |
|---|---|---|
| ModelArts **CodeLab** 免费算力 | **存在**，官方称「CodeLab 中预置了免费的算力规格，一键进入开发环境」 | `[官方]` <https://www.huaweicloud.com/product/modelarts/standard.html> |
| 该免费规格**是不是 910B** | **`[查不到]`** —— 官方页面**未标注芯片型号**；所有二手资料都指向「CPU / 小 GPU 体验规格」，**没有一处**说免费规格是 Ascend 910B | 同上 |
| 免费 Notebook 的额度细节 | 转述（**非官方**）：**限时 1 小时自动停止**，**72 小时**未再启动释放资源，**每账号最多 2 个**，EVS 免费 **5 GB**，不含 OBS 存储费 | `[博客]` <https://www.huoban.com/news/post/14232.html>（转载「云小课」，**未标日期**）⇒ 只能当 `[假设]` |
| **昇腾云服务**（Ascend 专属） | 产品存在，官方页在售 | `[官方]` <https://www.huaweicloud.com/product/modelarts/ascend-cloud.html> |
| 昇腾云 **910B 单卡免费试用 / 免费额度** | **`[查不到]`** —— 检索+抓取**没有找到任何**官方「免费 910B 单卡 N 小时」的条款 | 多次检索（bing/anysearch/tavily/exa）均无 |
| 910B **按需单价（元/卡/小时）** | **`[查不到]`** —— 华为云价格页 `pricing.html#/modelarts` 为 JS 渲染，`curl` 取不到数字；未做浏览器渲染 | — |
| 学生认证能否降低门槛 | `[查不到]` 对 910B；AutoDL 侧确有「学生认证/炼丹会员」通道（见 §4） | `[官方]` <https://www.autodl.com> 首页文案 |
| 昇腾专区（华为云侧入口） | 存在 | `[官方]` <https://ascend.developer.huaweicloud.com/home>（页面标注 2026-07-23） |

### 2.1 §2 的现实判断

- **实名**是硬门槛：华为云任何付费/试用资源都要实名认证（个人身份证）。
- **「免费 910B」这件事，在公开可检索范围内没有证据**。所有「免费」都是 **Notebook 体验规格**（CPU/小卡）+ **限时**，而且**不指向 Ascend**。
- ⇒ 若要走华为云，实际路径是 **按需付费开一台 910B 实例**，而**单价我没能核实**。**不要**在预算里写任何华为云 910B 数字。

---

## §3 昇腾社区 / 训练营 / 比赛配套环境

### 3.1 ⭐ `cannjudge.cn` 有没有「在线调试 / 自测」入口 —— **没有**

做了**代码级**核查（不是只点页面）：

| 核查动作 | 结果 |
|---|---|
| `GET /` | 200，**433 B** —— 纯 SPA 外壳：`<div id="app">` + `/app.css` + `/app.js` |
| `GET /docs`、`/swagger` | 均返回**同一份 433 B 外壳**（前端路由，不是 API 文档） |
| 探测 `/api/`、`/api/health`、`/api/problems`、`/api/v1/problems`、`/api/v1/health`、`/api/submissions`、`/api/contests`、`/api/user/info`、`/api/env`、`/api/debug`、`/api/run`、`/api/test`、`/api/compile` | **全部 404** |
| 反编译 `/app.js`（34,851 B）提取全部 API 路由 | **只有 7 个**（见下） |
| 懒加载分片 `./js/pages/{open,problem,me,group,group-admin,admin,auth,contest-registration,contest-screen}.js`、`./js/foundation.js`、`./js/services/*` | `problem.js` / `foundation.js` 取回只有 571 / 552 B（404 壳）；`open.js`（40,403 B）里的路由也只有报名/统计 |
| bundle 关键词命中数 | `debug`=**0**、`自测`=**0**、`调试`=**0**、`notebook`=**0**、`sandbox`=**0**、`msprof`=**0**、`pipe`=**0** |

**`/app.js` + `/js/pages/open.js` 里存在的全部后端路由**：

```
/api/submissions/global/list
/api/users/${encodeURIComponent(...)}
/api/problems/contest/${contestId}
/api/submissions/contest/${contest._id}/stats
/api/submissions/contest/${contestId}/stats
/api/contests/${contestId}/gitcode-signup/refresh
/api/contests/${contestId}/huawei-signup/refresh
/api/contests/${contestKey}/manage-permission
```

⇒ **`cannjudge.cn` 只提供「提交 + 排行榜 + 报名」**。**没有**在线编译、在线运行、在线自测、在线调试、在线 profiler 的任何入口。这与已知的 `/api/submissions/{id}`、`/api/testcases/{id}` 返回 `403` 互为印证：**平台侧根本不打算暴露测试用例或运行环境**。

- 附带情报：`gitcode-signup` / `huawei-signup` 说明报名走 **GitCode + 华为账号**双通道刷新。
- `[查不到]`：配套微信群 / 论坛帖里提到「调试环境」的任何一手记录（`hiascend` 论坛与微信不可检索）。

### 3.2 昇腾社区「在线开发」→ **HiDevLab**

`hiascend.com` 是 JS 渲染（任务书已知），我用**直接抓 HTML 再 GB18030 解码**绕过了乱码，从导航里抠出真实外链：

```
https://hidevlab.huawei.com/online-develop-intro     ← 「在线开发」的落地页
https://www.hiascend.com/developer/activities/cann20262
https://www.hiascend.com/developer/activities/details/ef4fd5a0902941588f977a9795573788
```

- `hidevlab.huawei.com/online-develop-intro`：**HTTP 200 但只有 1,439 B**，纯 SPA 外壳，**无 JS 渲染拿不到内容**；`https://hidevlab.huawei.com/` 亦然。
  ⇒ **它到底给不给 910B、多少时长、要不要企业资质：`[查不到]`**。这是个**未打开的盒子**，值得父级用真浏览器看一次（见 §8 第 1 条）。
- `hiascend.com/llms-content/...` 的 markdown 镜像**被 WAF 拦**（返回 "Please Enable JavaScript and Cookie" + fingerprintjs 脚本），**这条路走不通**——纠正任务书里「用 `asc.gitcode.com`/`raw.*` 绕 JS」的期待：**对 `hiascend.com` 本身无效**。

### 3.3 昇腾开发者计划 2026：换的是「积分」，不是「免费 910B」

`[官方]` <https://www.hiascend.com/developer-program>（GB18030 解码后读取）

- 体系 = **成长值 + 等级（Lv.1→Lv.6）** 与 **创作积分**；权益 = 身份荣誉 / 资源机会 / 服务权益。
- **「开发资源」通过「积分兑换中心」兑换**，页面两处门槛分别写作 **「≥1,000 积分」** 与 **「≥2,000 积分」**（原文如此，两处不一致，**按 1,000~2,000 记**）。
- 积分获得 = 社区学习 / 活动 / 任务 / 代码贡献 / 技术文章；**积分自获取之月起按自然年有效，超期失效**。
- 加入流程：**注册并登录昇腾社区 → 自动加入 → 参与互动积累成长值与积分**；**部分贡献需申报 + 审核**。

⇒ **「免费拿到 910B」在这条路上不是即时可得的**：要先攒积分，再兑换，且**兑换池里有没有 910B 单卡、多少小时，页面未载明 → `[查不到]`**。

### 3.4 `Atlas 200I DK A2` / `310B` / `310P` 能不能算 910B 的一部分指标

**不能。** 理由分两层：

1. **芯片不同**：`310B`/`310P`（Atlas 200I DK A2、Atlas 300I Duo 等）是**推理侧** SoC，`910B` 是**训练侧**，`V_S`（标量流水线）在两者上的**宽度、队列深度、双发策略都不同**。
2. **更关键：我们连「换算比例」都没有**——见 §5，`310P : 910B` 的 `V_S` 单价比例**公开文献里 `[查不到]`**。

⇒ **用 310B/310P 上的 `scalar_wait_time` 乘一个系数去顶 910B，是纯假设，不能写进价格表。**

### 3.5 §3 判决

| 通道 | 有没有 | 能不能拿到 910B 的 `scalar_wait_time` |
|---|---|---|
| `cannjudge.cn` 在线调试 | **没有**（代码级确证） | 不能 |
| 昇腾社区「在线开发」HiDevLab | 入口存在，**内容 `[查不到]`** | **未知** ← 唯一还值得开的盒子 |
| 昇腾开发者计划积分兑换 | 存在，需攒积分 + 审核 | `[查不到]` 兑换池有无 910B |
| CANN 训练营 / 比赛配套环境 | `[查不到]` 任何公开条款 | 不能 |
| Atlas 200I DK A2 / 310B / 310P | 能买到 | **不能**（芯片不同 + 无比例） |

---

## §4 第三方 910B 云租与价格

### 4.1 AutoDL：**真的有 910B，但是 `910B2`，而且是 ARM**

`[官方]` <https://www.autodl.com/docs/huawei_ascend/>（2026-11-04 抓取，正文可读）

官方原文（标题下第一句）：

> 注意当前 AutoDL 上的华为【**昇腾910B2 x 鲲鹏920**】 搭载的为 **ARM 系统**，因此以前您在 X86 CPU 机器上构建的镜像无法在此机器上使用

官方 `npu-smi info` 示例输出（同一页面）：

```
| 6     910B2               | OK            | 98.7     46     0    / 0      |
|       0                   | 0000:82:00.0  | 0        0    / 0    3330 / 65536  |
```

⇒ **确认：型号 = `910B2`；单 chip HBM = 65,536 MB = 64 GB。**

其他可核实事实（同页）：
- 需 `import torch_npu`，`cuda()` → `npu()`，设备名 `'npu'`。
- `npu-smi info` / `npu-smi info watch` 可用（**说明驱动 + 用户态工具齐全**）。
- 租 N 张卡时，**容器内 index 与宿主机 `npu-smi` 的 NPU INDEX 不一致**，代码里按 `0..N-1`。

**⚠️ 对我们最关键的一条**：我们榜面是 `910B`，而这里是 **`910B2`**；`msopprof` 的 cost model 里明确写的是 **`910B1`**。`910B1 / 910B2 / 910B3 / 910B4` 是**四个不同 SKU**（见 §4.2 的算力差），**`V_S` 单价是否相同 `[查不到]`**。

**价格**：**`[查不到]`**。
- `https://www.autodl.com/market/list` → 抓回 **3,177 B**，无 `910B`/`昇腾` 字样（JS 渲染）。
- `https://www.autodl.com/price/` → 抓回 **97 B**（JS 渲染）。
- ⇒ **不给数字。** 任何「AutoDL 910B 每小时 ¥X」的写法都是编的。

**镜像里有没有预装 CANN + msopprof？** **`[查不到]`**。
- 官方文档只演示「选我们做好的基础镜像里 PyTorch 框架的镜像 → `import torch_npu`」，**没有一句**提到 `msprof` / `msopprof` / `cann-toolkit` 的预装情况。

### 4.2 第三方整机报价（可核实的只有**月租**）

`[电商页面]` <https://www.anygpu.cn/910b.html>（GB18030 解码后读取，2026-11-04；币种 **CNY**）

| 配置 | `910B1` | `910B2` | `910B3` | `910B4` |
|---|---|---|---|---|
| 卡数 | 8× | 8× | 8× | 8× |
| **算力** | **8×414 TFLOPS** | **8×376 TFLOPS** | **8×313 TFLOPS** | **8×280 TFLOPS** |
| 显存 | 512 GB HBM2 | 512 GB HBM2 | 512 GB HBM2 | 256 GB HBM2 |
| CPU | 192 核 vCPU | 4×Kunpeng 920 | 192 核 vCPU | 4×Kunpeng 920, 48core |
| 内存 | 1536 GB DDR4 | 32×64GB | 1536 GB DDR4 | 32×32GB |
| 网络 | 50 Mbps / 不限流量 | 同 | 同 | 同 |
| 小时价 | **`锟?`（源 HTML 打码）** | **打码** | **打码** | **打码** |
| 月租（会员） | 打码 | **¥13,200** | 打码 | **¥10,560** |
| 月租（非会员） | 打码 | **¥15,000** | 打码 | **¥12,000** |

**这张表回答了两个问题：**

1. **`910B1/B2/B3/B4` 确实是四个 SKU，算力 414 / 376 / 313 / 280 TFLOPS（8 卡），即单卡 51.75 / 47.0 / 39.1 / 35.0 TFLOPS。**
   ⚠️ 这是 **Cube/矩阵算力**，**不是** scalar 流水线吞吐。**不能用它推 `V_S` 比例。**
2. **小时价拿不到**（源页面把 `/小时` 前面的数字渲染成 `锟?`，是编码/占位符丢失，不是我没解对——同一页面里的月租数字能正常解出，说明解码是对的，是那几个数字本身在 HTML 里就不可得）。

### 4.3 其他平台

| 平台 | 910B 有无 | 价格 |
|---|---|---|
| `揽睿星舟` | `[查不到]` | `[查不到]` |
| `共绩算力` | `[查不到]` | `[查不到]` |
| `优云智算` | `[查不到]` | `[查不到]` |
| `恒源云` | `[查不到]` | `[查不到]` |
| `潞晨云` | 二手页面提「涵盖…华为昇腾910B」`[博客]` | `[查不到]` |

⚠️ 检索环境本身也不稳：`bing` 多次返回 0 结果、`exa` 进入冷却（anti-bot）、`tavily` 被降级。⇒ 上表「`[查不到]`」的**含义是「本轮未能核实」，不是「确认没有」**。

---

## §5 `310P` / `910A` / `790` 的替代性

### 5.1 需要的是什么

我们需要的是：**`V_S` 上一条标量指令（或一次同步排空）值多少拍**，以及 **`910B : 其他芯片` 的标量吞吐比例**。

### 5.2 检索结论

| 想找的比例 | 结论 |
|---|---|
| **`310P` 与 `910B` 的 `V_S` 单价/吞吐比例** | **`[查不到]`** |
| `310B` 与 `910B` 的标量吞吐比例 | **`[查不到]`** |
| `910A` 与 `910B` 的标量吞吐比例 | **`[查不到]`**（只有 Cube：910B FP16 400 vs 910A 256 TFLOPS，`[博客]` flopper.io） |
| `790` 与 `910B` 的标量比例 | **`[查不到]`** |
| `910B1/B2/B3/B4` 之间 `V_S` 是否同价 | **`[查不到]`** |
| 任何官方「标量流水线每指令拍数」跨芯片表 | **`[查不到]`** |

**能查到的跨型号数字全部是 Cube / FP16 / INT8 算力**：
- `910B1/B2/B3/B4` = 8×414 / 8×376 / 8×313 / 8×280 TFLOPS（§4.2，`[电商页面]`）
- `910B` 280 TFLOPS FP16 / 560 TOPS INT8，64 GB HBM2e，OAM，310 W，7 nm（`[博客]` mirrorfrog）
- `910A` 256 TFLOPS vs `910B` 400 TFLOPS（`[博客]` flopper.io）

⇒ 这些**没有一个是标量流水线指标**。用 Cube 算力比（如 414/376 = 1.101）去缩放 `V_S` 拍数，是**把矩阵单元的比例强加给标量单元**，**没有任何依据**。

### 5.3 §5 判决（必须原样呈现）

> **`310P` / `910A` / `790` 不能替代 `910B`。`V_S` 单价的跨芯片比例关系 = `[查不到]`。**
> **不存在任何「用便宜卡标定比例」的公开依据。不要写「应该差不多」。**

唯一可以保留的、**同芯片内**的事实（§6 实测，1800 MHz，同一颗 910B）：`V_S single` / `V_S dual` 在**同一次采集的不同 block 之间几乎恒定**（如 gmmact 32 个 block 的 `single` 全 = 1117 拍、`dual` 全 = 3175 拍），说明这两个量在**同一颗芯片上高度确定**——但**跨芯片不可推**。

---

## §6 ⭐ 两个已有真机 CSV 的仓库：全量数据汇总

> 本节是**本机唯一能拿到的硬数字**。所有数值均为本人从 `raw.githubusercontent.com` 取回原始 CSV 后在**本机解析**所得（脚本：`w571y_910bacc/final_table.py`，`agg.py`；原始文件落在 `w571y_910bacc/chiro/`、`w571y_910bacc/kda/`）。

### 6.1 仓库 A：`chiro2001/deepseek-v4.1-flash-ascend910B` —— **有 7 份原始 CSV**

- `[代码]` <https://github.com/chiro2001/deepseek-v4.1-flash-ascend910B>
- `gh api` 元数据：size 66,701 KB，`pushed_at = 2026-10-23T15:37:58Z`，默认分支 `main`。
- **全仓 `git/trees?recursive=1` 检索结果**：`PipeUtilization.csv` **7 份**、`ResourceConflictRatio.csv` **5 份**、`OpBasicInfo.csv` **4 份**、`ArithmeticUtilization.csv` / `Memory.csv` / `MemoryUB.csv` 各若干。
- ⚠️ 比 `W571y_SIM_WAIT_TIME_FEASIBILITY.md` §4.1 已知的 **2 份多出 5 份**：`activation_microarch/{default,memory_detail}` 与 `goal20/{gmmact,sfa_c128,sfa_c2}`。

#### 6.1.1 频率锚定：**7 份 CSV 各自独立自证 1800 MHz**

对**每一份** CSV 取 `median(aiv_total_cycles / aiv_time)`，7 份**全部精确等于 1800.0**。另有 2 份 `OpBasicInfo.csv` 白纸黑字写着：

```
Op Name,Op Type,Task Duration(us),Block Dim,Mix Block Dim,Device Id,Pid,Current Freq,Rated Freq,
clamped_swiglu_kernel,vector,2.899942,2,NA,4,18578,1800,1800,
post_kernel,vector,6.960139,1,NA,14,250,1800,1800,
```

⇒ **`Current Freq = 1800`，`Rated Freq = 1800`，即无降频、主频 1.8 GHz。** 这一条现在有**九重独立证据**（7 份 CSV 自证 + 2 份 OpBasicInfo 明写），不是假设。

#### 6.1.2 主表：7 次采集 × 8 个量的**块间均值**（单位：**拍**）

| 采集（OPPROF / 目录） | 行数 | AIC 行 | AIV 行 | AIV 墙 | `V_S` busy 总 | **`V_S` wait** | **`V_S` vector_stall** | `V_S` wait_ib | `V_S` single | `V_S` dual | VEC busy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw/Default`（op=`post_kernel`, block_dim=1, dev=14） | 1 | 0 | 1 | 11586 | 5890 | **1174** | **0** | 4484 | 401 | 883 | 2088 |
| `raw/MemoryDetail`（同上，换 metric 组） | 1 | 0 | 1 | 11381 | 5796 | **1063** | **0** | 4590 | 399 | 884 | 2069 |
| `activation_microarch/default` `OPPROF_20261009144644_SOXRTVMQRWFNNDWS`（op=`clamped_swiglu_kernel`, block_dim=2, dev=4） | 2 | 0 | 2 | 4027 | 1057 | **337** | **0** | 2177 | 121 | 154 | 521 |
| `activation_microarch/memory_detail` `OPPROF_20261009144656_BXEVKCQIMZWMFOPH`（同上） | 2 | 0 | 2 | 3816 | 986 | **428** | **0** | 1792 | 123 | 152 | 519 |
| `goal20/sfa_c128_default_v1` `OPPROF_20261009171236_PBDMAWEKPLZZWXMS`（op `[查不到]`） | 72 | 24 | 48 | 25864 | 15537 | **9704** | **54** | 2284 | 205 | 219 | 304 |
| `goal20/sfa_c2_default_v1` `OPPROF_20261009171646_CYBBYXXWJMGELTFY`（op `[查不到]`） | 72 | 24 | 48 | 23604 | 14277 | **6976** | **76** | 2437 | 366 | 522 | 386 |
| `goal20/gmmact_default_v1` `OPPROF_20261009194254_ZFOTWPXJJEPUANVE`（op `[查不到]`） | 32 | 0 | 32 | 30348 | 8350 | **21497** | **0** | 40 | 1117 | 3175 | 19969 |

（`AIV 墙` = `aiv_time` 折算；`op` 名取自同目录 `OpBasicInfo.csv`，`goal20` 三组**没有** `OpBasicInfo.csv`，故 `[查不到]`。）

#### 6.1.3 逐采集 min..max（**拍**），5 个目标字段一个不漏

**`raw/Default`**（1 个 AIV block，全为定值）
`V_S wait` 1174 ｜ `vector_stall` 0 ｜ `wait_ib` 4484 ｜ `single` 401 ｜ `dual` 883 ｜ `V_S` busy 5890 ｜ 墙 11586

**`raw/MemoryDetail`**（1 个 AIV block）
`V_S wait` 1063 ｜ `vector_stall` 0 ｜ `wait_ib` 4590 ｜ `single` 399 ｜ `dual` 884 ｜ busy 5796 ｜ 墙 11381

**`activation/default`（clamped_swiglu，2 blocks）**
`V_S wait` 284…391（均 337）｜ `vector_stall` 0…0 ｜ `wait_ib` 1985…2368（均 2177）｜ `single` 120…123 ｜ `dual` 153…154 ｜ busy 917…1198 ｜ 墙 3963…4092

**`activation/memory_detail`（clamped_swiglu，2 blocks）**
`V_S wait` 231…625（均 428）｜ `vector_stall` 0…0 ｜ `wait_ib` 1689…1896（均 1792）｜ `single` 123…124 ｜ `dual` 152…153 ｜ busy 869…1104 ｜ 墙 3621…4012

**`goal20/sfa_c128`（48 AIV blocks）**
`V_S wait` **6633…10462**（均 9704）｜ `vector_stall` **0…1298**（均 54）｜ `wait_ib` **557…9256**（均 2284）｜ `single` 163…1227（均 205）｜ `dual` 148…2061（均 219）｜ busy 4897…29677 ｜ 墙 **12425…50879**

**`goal20/sfa_c2`（48 AIV blocks）**
`V_S wait` **5709…7755**（均 6976）｜ `vector_stall` **0…2052**（均 76）｜ `wait_ib` **406…4979**（均 2437）｜ `single` 161…5000（均 366）｜ `dual` 148…9119（均 522）｜ busy 4149…45201 ｜ 墙 **12216…75006**

**`goal20/gmmact`（32 AIV blocks）**
`V_S wait` **20580…22794**（均 **21497**）｜ `vector_stall` **0…0**｜ `wait_ib` 38…48（均 40）｜ `single` **1117…1117（零抖动）** ｜ `dual` **3175…3175（零抖动）** ｜ busy 6856…9921 ｜ 墙 28377…32519

#### 6.1.4 三个**直接可用**的结论

**① `V_S wait` 的实测跨度是 337 ~ 21,497 拍，约 64×。**
⇒ **不存在单一的「`V_S` 等待单价」。** 同一颗芯片、同一 1.8 GHz、同为 `vector` 类 kernel，`scalar_wait_time` 从占墙 8.4% 到 70.8%。任何把它当常数的模型都会被这 64 倍打穿。

各采集的 `V_S wait / 墙`：

| 采集 | 比值 |
|---|---:|
| `clamped_swiglu`（activation/default） | **8.4%** |
| `raw/MemoryDetail` | 9.3% |
| `raw/Default` | 10.1% |
| `clamped_swiglu`（memory_detail） | 11.2% |
| `sfa_c2` | **29.6%** |
| `sfa_c128` | **37.5%** |
| `gmmact` | **70.8%** |

**② `vector_stall = 0` 与 `V_S wait 极大` 可以同时成立 —— 这对 P2 判据是**第二次**反证。**
`gmmact`：`V_S wait` = **21,497 拍（70.8% 墙）**，而 `vector_stall` = **精确 0**；同时 `VEC busy` = **19,969 拍（65.8% 墙）**。
⇒ **「scalar 大量等在 vector 上」在一个 `vector_stall` 恰为 0 的 kernel 上真实发生了。**
**`vector_stall ≈ 0` ⇒「机制不成立」这条推理是错的**——它在 `raw/Default`、`activation/*` 上也是 0，但 `wait` 分别是 1174 / 337 / 428 拍，全都非零。
（这与 `W571y_SIM_WAIT_TIME_FEASIBILITY.md` §4.2 从 `kda-ascendc` 得到的「反向锚点」**方向一致**，且现在有了**原始 CSV**支撑，不再是散文转述。）

**③ `single` / `dual` 在同一次采集内几乎不随 block 抖动，`wait` 抖动极大。**
`gmmact` 的 32 个 block：`single` 全部 1117、`dual` 全部 3175（**零方差**），而 `wait` 在 20580…22794 之间摆。`activation/default` 的 2 个 block：`single` 120/123、`dual` 153/154。
⇒ 这两个字段更像**确定性的发射占用**（拍数由指令流决定），而 `wait` 是**由竞争/排队决定的**。这为「`single`/`dual` 可取定值、`wait` 必须实测」提供了实测依据。

#### 6.1.5 ⚠️ 一个必须写进未证实清单的观察：5 个字段**不是**可加的分解

以 `raw/Default` 为例：`busy 5890 + wait_ib 4484 + wait 1174 = 11548`，墙 = 11586，**吻合到 0.33%**。
但 `sfa_c128`：`15537 + 2284 + 9704 = 27525`，墙 = 25864 ⇒ **超出 6.4%**。
`gmmact`：`8350 + 40 + 21497 = 29887`，墙 = 30348 ⇒ 吻合到 1.5%。
`activation/default`：`1057 + 2177 + 337 = 3571`，墙 4027 ⇒ 只到 **88.7%**。

⇒ **不同采集的字段记账口径不一致（或存在重叠/漏项）。** 官方字段定义（见 `W571y_FLAG_PRICE_LIT.md` §7.89）**没有**承诺这 5 项构成墙的完全分解。
**结论：可以逐字段引用数值，不可以把它们相加当墙，也不可以由「差多少」反推隐藏开销。** 这一条应写进 §8。

#### 6.1.6 `ResourceConflictRatio` 实测：**抢占总比只有 0.17% ~ 1.18%**

第 6.1.2 节是 `PipeUtilization`；同一个仓库还入库了 **5 份** `ResourceConflictRatio.csv`（**注意：`goal20/gmmact` 与 `goal20/sfa_c2` 没有**，所以只有 5/7 个采集有抢占数据）。列名：`aiv_vec_total_cflt_ratio` / `aiv_vec_bankgroup_cflt_ratio` / `aiv_vec_bank_cflt_ratio` / `aiv_vec_resc_cflt_ratio` / `aiv_vec_mte_cflt_ratio` / `aiv_vec_wait_ratio` / `aiv_mte2_wait_ratio` / `aiv_mte3_wait_ratio`。

| 采集 | AIV 行 | `vec_total_cflt` | `bankgroup_cflt` | `bank_cflt` | `resc_cflt` | **`vec_mte_cflt`** | `vec_wait` | `mte2_wait` | `mte3_wait` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `raw/Default` | 1 | **0.011566** | 0.008804 | 0.002589 | 0.000173 | **0.000000** | 0.089850 | 0.000000 | 0.001554 |
| `raw/MemoryDetail` | 1 | **0.011774** | 0.008962 | 0.002636 | 0.000176 | **0.000000** | 0.081715 | 0.000000 | 0.001582 |
| `activation/default`（2 blocks） | 2 | **0.004967**<br>(0.004888…0.005047) | 0.004222 | 0.000745 | **0.000000** | **0.000000** | **0.241711**<br>(0.203079…0.280343) | 0.014887 | 0.040603 |
| `activation/memory_detail`（2 blocks） | 2 | **0.005530**<br>(0.004985…0.006076) | 0.004466 | 0.001064 | **0.000000** | **0.000000** | **0.232506**<br>(0.219000…0.246012) | 0.046951 | 0.052892 |
| `goal20/sfa_c128`（48 blocks） | 48 | **0.001664**<br>(**0…0.039946**) | 0.001140 | 0.000525 | **0.000000** | **0.000000** | **0.003321**<br>(**0…0.081649**) | 0.002686<br>(0…0.067330) | 0.007061<br>(0…0.180143) |

（频率自证：本批文件的 `aiv_total_cycles / aiv_time` 落在 **1799~1800**，个别算出 1799 是 CSV 只保留 6 位小数造成的**量化误差**，不是降频——`OpBasicInfo.csv` 明写 `Rated Freq 1800`。）

**三条可直接用的结论：**

**① `vec_total_cflt_ratio` 在真 910B 上是千分之几到百分之一。**
跨 5 个采集、53 个 block，均值区间 **0.0017 ~ 0.0118**，最坏的单个 block 也只有 **0.0399**（`sfa_c128` 的某一个 block）。
⇒ **这些 kernel 上 bank 冲突根本不是瓶颈。** 任何模型若把「抢占总比」算到 10% 量级，与实测差一个数量级。

**② `vec_mte_cflt_ratio` 恒为 `0.000000`，5 个采集、53 个 block 无一例外。**
⇒ 在这批 kernel 上 **vector 与 MTE 之间的资源抢占一次都没发生**。这个字段在本批数据里是**恒零列**，不能用来定价。

**③ 与 §6.1.5 不同，`ResourceConflictRatio` 的三项**是可加的**（这点可以放心）。**
逐条验证：`bankgroup + bank + resc = 0.008804 + 0.002589 + 0.000173 = 0.011566` = `vec_total_cflt` **精确相等**（其余 4 个采集亦然）。
⇒ **同一份 CSV 内部，抢占比是干净的三项分解；而 `PipeUtilization` 的 5 个时间字段不是。** 两者结论相反，必须分开记。

**④ 一个反直觉的对照：`vec_wait_ratio` 与 `scalar_wait_time` 不同向。**
`activation/clamped_swiglu` 的 `vec_wait_ratio` 高达 **0.24**（scalar 有 1/4 时间在等 vector），但它的 `aiv_scalar_wait_time` 只占墙 **8.4%**（337/4027 拍，§6.1.4）；反过来 `goal20/sfa_c128` 的 `vec_wait_ratio` 只有 **0.0033**，而 `scalar_wait_time` 占墙 **37.5%**（9704/25864 拍）。
⇒ **`vec_wait_ratio` 与 `aiv_scalar_wait_time` 是两个不同的量，不能互相换算、不能互相替代。** 这条应写进 §8。

### 6.2 仓库 B：`UsernameFull/kda-ascendc` —— **没有原始 CSV，只有散文数字**

- `[代码]` <https://github.com/UsernameFull/kda-ascendc>，size 6,502 KB，`pushed_at = 2026-10-13T01:32:12Z`。
- **全仓检索 `PipeUtilization|ResourceConflictRatio|OpBasicInfo|ArithmeticUtilization`：命中 0 个数据文件**，只命中 1 个**解析脚本** `tools/parse_msop_pipeutilization.py`。
- 该仓库的 `docs/artifacts/*.csv`（`k2_producer_consumer_lifetime.csv`、`stage_lifecycle.csv`、`stage_slot_map.csv`）是**静态生命周期/槽位表**，**不是 profiler 输出**，**不含任何拍数**。

#### 6.2.1 它贡献的是：**可复用的 910B 采集命令**（这才是真正值钱的东西）

`tools/msprof_op_kda.py` 的 docstring 里有**一条在真 910B 上跑通过的完整命令**（`[代码]`）：

```bash
KDA_CHUNK=64 ASCEND_RT_VISIBLE_DEVICES=3 \
  msprof op --application="python3 tools/msprof_op_kda.py" \
            --aic-metrics=PipeUtilization --kernel-name=kda_solve_assemble \
            --launch-count=1 --output=/tmp/msprof_out
```

要点（对我们直接可套用）：
- `msprof op` profile 的是**一个可执行进程**，所以要一个「跑一次就 exit」的 driver 脚本；
- `--aic-metrics=PipeUtilization` **就是**产出 §6.1 那张表的开关；
- `--kernel-name=<名字>` 精确锁定一个 kernel（否则会被同进程的其它 kernel 污染）；
- `--launch-count=1` 只要一次发射。

⇒ **这就是路线 ②（租卡）要执行的唯一一条命令的模板**，且来自一个**已经把它跑通并读到 CSV** 的第三方。

#### 6.2.2 它的散文数字（只能当 `[假设]`，因为无原始 CSV 可核）

`docs/ASCENDC_V1_REFACTOR_PLAN_20260913.md`（304,068 B）里共 **3 处** 提到 `scalar_vector_stall`，**0 处** 提到 `scalar_wait_time`：

| 行号 | 原文（截取） |
|---|---|
| L3599 | "`scalar_vector_stall` 612.3 而 `scalar_mte2/mte3_stall` 全为 0；四项和/墙 = 1.464（有重叠）。" |
| L3809 | "`scalar_vector_stall` 612.3 us、零 MTE 停顿，是本核标量等自己的向量队列，不是等 Cube。"（`612.3` 后紧跟的单位是**原文自带的**，此处照抄以求可核对；下文一律折算成拍） |
| L4119 | "vec 的 min/max 只有 13.548/13.571（块间零抖动，确定性指令流），**vec 是硬地板**；`scalar_vector_stall` 12.321（scalar 64% 时间在等 vector 排空）——发射与排空基本串行。icache miss 0。" |

- **L3599/L3809 自己就写了「四项和/墙 = 1.464（有重叠）」** ⇒ **作者本人确认了 §6.1.5 的非可加性**，这是一条独立旁证。
- 把 L4119 按 1800 折算：墙 ≈ 19.27 × 1800 ≈ **34,686 拍**、vec ≈ 13.548 × 1800 ≈ **24,386 拍**、`vector_stall` ≈ 12.321 × 1800 ≈ **22,178 拍** ⇒ `stall/vec` ≈ **90.9%**。
  这与 `W571y_SIM_WAIT_TIME_FEASIBILITY.md` §4.2 已记录的 34,682 / 24,401 / 22,178 **一致**（差在取整），**父级此前的折算无误**。
- 另一组（L3599/L3809，`612.3`）：若同一口径，墙 ≈ 612.3/0.464…——**原文给的是「四项和/墙 = 1.464」，无法唯一反解墙**，故**不折算**，只记原文。

⚠️ **注意 `vector_stall` 的量级反差**：
- `chiro2001` 的 **7 份原始 CSV** 里，`vector_stall` 最大只有 **2,052 拍**（`sfa_c2` 的单个 block），均值 0~76 拍。
- `kda-ascendc` 的**散文**里是 **22,178 拍**（占墙 64%）。
⇒ **这两批数据不是同一个数量级**。可能原因：kernel 形态不同（`kda` 是 vector 极密的重内核，`chiro` 是推理侧轻 kernel），或 `kda` 的数字来自**不同 metric 组/不同 CANN 版本**。
**在拿到 `kda` 的原始 CSV 之前，22,178 这个数只能当 `[假设]` 用。**

### 6.3 两仓库对照

| 项 | `chiro2001/...ascend910B` | `UsernameFull/kda-ascendc` |
|---|---|---|
| 原始 `PipeUtilization.csv` | **7 份** ✅ | **0 份** ❌ |
| 原始 `ResourceConflictRatio.csv` | 5 份 ✅ | 0 ❌ |
| `OpBasicInfo.csv`（含频率） | 4 份 ✅ | 0 ❌ |
| 频率证据 | **1800/1800 明写 + 7 份自证** | 仅在散文里隐含（按 1800 折算能对上） |
| `scalar_wait_time` | **7 组实测** ✅ | **0 处**（只有 `vector_stall`） |
| `vector_stall` 量级 | 0 ~ 2052 拍 | 散文称 22,178 拍 `[假设]` |
| 采集命令模板 | 有 `formal_a322_profile/*.log`（`msprof op` 的完整日志，含 `Current Freq` 回显） | **有完整可复制命令** ✅ |
| 芯片后缀 | `npu-smi` 显示 `Ascend910` 别名、64 GB/chip、`npu-smi 26.1.1`；**`910B1/B2/B3/B4` 具体哪个 `[查不到]`** | 仓库名为 `kda-ascendc`，散文称 910B；**具体后缀 `[查不到]`** |

**`chiro2001` 的 `npu-smi` 原文**（`evidence/ced_smla_ori_view_ab_20260924/npu_smi_after_metadata.txt`）：

```
| npu-smi 26.1.1                              Version: 26.1.1      |
| 0     Ascend910           | OK  | 199.1  57  ...  HBM-Usage 3147 / 65536 |
| 1     Ascend910           | OK  | 80     58  ...  HBM-Usage 44961/ 65536 |
```

⇒ **芯片标识别名为 `Ascend910`、单 die 64 GB HBM**。这是 910B 系列（A2）的容量特征，但**没有** `910B1/B2/B3/B4` 的区分信息。

---

## §7 三条路线的成本 / 时间 / 信息量对比

### 7.1 对比表

| | **① 读已公开 CSV**（`chiro2001`） | **② AutoDL 租 `910B2` 跑一次 `msprof op`** | **③ `cannsim` 免卡仿真** |
|---|---|---|---|
| **本机可执行？** | **✅ 可以**（HTTP 取文本 + 本地解析，已做完） | ❌ 需要连远程 NPU 主机 | ❌ **不能**（Linux-only 安装器；无 WSL/Docker） |
| **钱** | **¥0** | 1 卡 × 1~2 小时；**单价 `[查不到]`**（月租参考 ¥13,200/月会员价，**不可直接折时**） | ¥0（但要 Linux） |
| **时间** | **已完成，0 分钟** | 实名 + 开实例 + 确认 CANN/msprof + 编译 + 采集 ≈ 半天~1 天（`[假设]`） | 若强行在 Linux 上做：下 1.77 GiB + 装 toolkit + 装 172 单元环境 ≈ 2~4 小时（`[假设]`） |
| **芯片对不对** | **910B 系列（后缀 `[查不到]`），1800 MHz 实测** | **`910B2`**（榜面是 `910B`；`msopprof` cost model 写 `910B1`）——**后缀不同** | **`Ascend950`**——**代际不同，完全错** |
| **是不是我方 kernel** | ❌ 不是 | **✅ 是** | ✅ 是（但跑在错的芯片模型上） |
| **能拿到 5 个字段吗** | **✅ 7 组全有**（`wait`/`vector_stall`/`wait_ib`/`single`/`dual`） | **✅ 能** | **❌ 结构上没有** |
| **信息量（对「我方单价」）** | **中高**：给出真实量级、真实跨度（337~21497 拍）、`vector_stall=0` 反证、`single/dual` 确定性 | **最高**：我方 kernel 自己的 5 个数 | **0** |
| **合规风险** | 无 | **需把 kernel 源放到第三方 ARM 机器**（见 §7.4） | 无 |

### 7.2 排序与推荐

1. **立刻用 ①**（已完成）。它的价值不是「替代实测」，而是**把价格的可行区间钉死**：`scalar_wait_time` 在真 910B 上横跨 **337 ~ 21,497 拍**，且**与 `vector_stall` 不相关**（`gmmact`：wait 21497 拍 / stall 0 拍）。任何「一个常数单价 × 指令数」的模型都必须先解释这 64 倍。
2. **② 是唯一能拿到我方 5 个字段的路**，但它有两个未决前提：**价格未知** + **要不要把 kernel 源放到第三方机器**（§7.4）。这需要父级/用户决策，**不是本 agent 能自行做的**。
3. **③ 直接划掉**。它连「910B」都不是，且没有目标字段。`Cryspia` 仓库本身是好东西（172 个可跑算子、API 覆盖度调查），**只是答不了本题**。

### 7.3 如果走 ②，最小可行步骤（基于 §6.2.1 的真机命令模板）

```
# 0) 前提：实例上 `npu-smi info` 能看到 910B2；`which msprof` 有输出
# 1) 一个只跑一次就 exit 的 driver 脚本（照 tools/msprof_op_kda.py 的形状）
# 2) 采集：
ASCEND_RT_VISIBLE_DEVICES=0 \
  msprof op --application="python3 driver.py" \
            --aic-metrics=PipeUtilization,ResourceConflictRatio \
            --kernel-name=<我方kernel名> --launch-count=1 --output=./out
# 3) 读 ./out/**/PipeUtilization.csv 的 5 列：
#    aiv_scalar_wait_time / aiv_scalar_vector_stall_time /
#    aiv_scalar_wait_ib_time / aiv_scalar_single_time / aiv_scalar_dual_time
# 4) 用 `aiv_total_cycles / aiv_time` 现场复核主频（§6.1.1 的自证法）
# 5) 解析脚本可直接复用 kda-ascendc 的 tools/parse_msop_pipeutilization.py
```

`--aic-metrics` 同一份 `PipeUtilization` 就够（`ResourceConflictRatio` 是加分项，能看抢占比）。

### 7.4 ⚠️ 走 ② 的合规/纪律问题（**必须由父级决策**）

- 任务纪律原文：**「绝不改 kernel 源，绝不提交」**。
- 路线 ② **不提交到 `cannjudge`**（不是榜单提交），但**需要把 kernel 源复制到 AutoDL 的 ARM 实例上编译运行**。这在字面上不违反「不提交」，但在**实质上把 kernel 源放到了第三方机器**。
- 因此：**本 agent 不执行 ②，也不建议在未获明确授权前执行。** 若父级决定走，需要显式确认「允许把 kernel 源放到第三方租用算力上」。
- 另：AutoDL 是 **ARM（鲲鹏920）**，本地 x86 交叉编译产物不可用，必须在实例上原生编译——这会额外增加一次「编译能不能过」的风险。

---

## §8 未证实清单

| # | 未证实的东西 | 现状 | 怎么才能证实 |
|---|---|---|---|
| 1 | **HiDevLab（`hidevlab.huawei.com/online-develop-intro`）到底给不给 910B、多少时长、要不要资质** | 页面 1,439 B 纯 SPA 壳，**内容 `[查不到]`** | 用真浏览器登录后看一次 |
| 2 | **AutoDL `910B2` 的按小时单价** | 市场页/价格页均 JS 渲染，抓到 3,177 B / 97 B，无数字 → `[查不到]` | 登录控制台看实例创建页，或用官方 API |
| 3 | **AutoDL 镜像是否预装 `msprof`/`msopprof`** | 官方文档只讲 `torch_npu`，**未载明** → `[查不到]` | 起一台实例 `which msprof` |
| 4 | 华为云 **910B 按需单价（元/卡/小时）** | 价格页 JS 渲染 → `[查不到]` | 登录华为云价格计算器 |
| 5 | 华为云有无 **910B 单卡免费额度** | 检索不到任何官方条款 → `[查不到]` | 咨询售前；查活动页 |
| 6 | 昇腾开发者计划**积分兑换池**里有无 910B 单卡、多少小时 | 页面只说「开发资源 积分兑换，≥1,000~2,000 积分」 → `[查不到]` | 攒够积分进兑换中心 |
| 7 | `chiro2001` 那 7 次采集的**芯片后缀**（`910B1/B2/B3/B4`） | `npu-smi` 只显示 `Ascend910` 别名、64 GB/chip → `[查不到]` | 问作者；或看 `npu-smi info -t board` |
| 8 | `kda-ascendc` 的 `vector_stall = 22,178 拍` 是否可复现 | 无原始 CSV，只有散文 → **`[假设]`** | 拿到它的 `OPPROF_*` 目录 |
| 9 | **`V_S` 的 `wait / wait_ib / single / dual` 是否构成墙的完全分解** | **实测显示不一致**（Default 吻合 0.33%，`sfa_c128` 超 6.4%，`clamped` 只到 88.7%）；`kda` 作者也自述「四项和/墙 = 1.464（有重叠）」 | 需要 Huawei 官方字段语义文档（`W571y_FLAG_PRICE_LIT.md` §7.89 未覆盖这一层） |
| 10 | `310P`/`910B` 的 `V_S` 比例 | **`[查不到]`** | 只能靠同一 kernel 在两颗芯片上各跑一次 `PipeUtilization` |
| 11 | `910B1/B2/B3/B4` 之间 `V_S` 是否同价 | **`[查不到]`**（只知道 Cube 算力 414/376/313/280） | 同上 |
| 12 | CANN 9.1.0-beta.1 toolkit **解包后**占多少磁盘 | **`[查不到]`**（只测到下载 1.77 GiB） | 在 Linux 上装一次 |
| 13 | `揽睿星舟/共绩算力/优云智算/恒源云` 有无 910B | 本轮检索环境不稳（`bing` 空结果、`exa` 冷却） → **「未核实」≠「没有」** | 换网络/换引擎重查 |
| 14 | `cannjudge` 配套微信群/论坛里提过的「调试环境」 | **`[查不到]`** | 微信群不可检索 |
| 15 | 「我方 kernel 在 910B 上的 5 个字段」 | **本机=无解**；只能路线 ②（需授权 + 未知价格） | 租卡实测 |
| 16 | `vec_wait_ratio` 与 `aiv_scalar_wait_time` 的**对应关系** | **实测显示不同向**（`clamped_swiglu`：`vec_wait` 0.24 但 `scalar_wait` 仅占墙 8.4%；`sfa_c128`：`vec_wait` 仅 0.0033 但 `scalar_wait` 占墙 37.5%）⇒ **不可互换** | 需要官方字段语义文档；或同一 kernel 两组量都采一次 |
| 17 | `goal20/gmmact` 与 `goal20/sfa_c2` 的 `ResourceConflictRatio.csv` | 仓库里**没有这两个目录的 RCR 文件**（只有 5/7 个采集有），**原因 `[查不到]`**（可能当时没加 `--aic-metrics=...,ResourceConflictRatio`） | 问作者；或自己在 ② 上补采 |
| 18 | 「在真 910B 上把抢占总比做到 10% 量级」是否可能 | 实测 5 个采集 53 个 block 全部 ≤ **3.99%**，均值 ≤ **1.18%** ⇒ **本批数据不支持 10% 量级**（但样本只有 5 个 kernel） | 需要更多不同形态的 kernel 样本 |

---

## §9 参考链接表

| # | 链接 | 类型 | 用途 | 访问日期 |
|---|---|---|---|---|
| 1 | <https://github.com/Cryspia/cann-api-explorer> | `[代码]` | cannsim 免卡方案；172 算子表 | 2026-11-04 |
| 2 | <https://raw.githubusercontent.com/Cryspia/cann-api-explorer/HEAD/install.sh> | `[代码]` | CANN 直链（L47）、**「只支持 Ascend950/960」（L62–L65）** | 2026-11-04 |
| 3 | <https://raw.githubusercontent.com/Cryspia/cann-api-explorer/HEAD/README.md> | `[代码]` | 系统要求、SOC、track 覆盖 | 2026-11-04 |
| 4 | <https://raw.githubusercontent.com/Cryspia/cann-api-explorer/HEAD/reports/PERF.md> | `[代码]` | **产出只有「指令数 + 估算时间」**；Cycles 表非本仓结果 | 2026-11-04 |
| 5 | <https://raw.githubusercontent.com/Cryspia/cann-api-explorer/HEAD/reports/INDEX.md> | `[代码]` | 172 单元总表（无 EVD/QR） | 2026-11-04 |
| 6 | <https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.1.T1/Ascend-cann_9.1.0-beta.1_linux-x86_64.run> | `[官方]` | **1,902,219,538 B** | 2026-11-04 |
| 7 | <https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.1.T1/Ascend-cann_9.1.0-beta.1_linux-aarch64.run> | `[官方]` | **1,905,844,678 B** | 2026-11-04 |
| 8 | <https://github.com/chiro2001/deepseek-v4.1-flash-ascend910B> | `[代码]` | **7 份原始 `PipeUtilization.csv`** | 2026-11-04 |
| 9 | <https://raw.githubusercontent.com/chiro2001/deepseek-v4.1-flash-ascend910B/HEAD/experiments/operator_stack/evidence/formal_a322_profile/raw/Default/PipeUtilization.csv> | `[代码]` | `post_kernel` 实测 5 字段 | 2026-11-04 |
| 10 | <https://raw.githubusercontent.com/chiro2001/deepseek-v4.1-flash-ascend910B/HEAD/experiments/operator_optimization/evidence/goal20/goal20_gmmact_default_v1/OPPROF_20261009194254_ZFOTWPXJJEPUANVE/PipeUtilization.csv> | `[代码]` | **`wait` 21497 拍 / `stall` 0 拍**（P2 反证） | 2026-11-04 |
| 11 | <https://raw.githubusercontent.com/chiro2001/deepseek-v4.1-flash-ascend910B/HEAD/experiments/operator_optimization/evidence/goal20/goal20_sfa_c128_default_v1/OPPROF_20261009171236_PBDMAWEKPLZZWXMS/PipeUtilization.csv> | `[代码]` | 48 AIV + 24 AIC 行 | 2026-11-04 |
| 12 | <https://raw.githubusercontent.com/chiro2001/deepseek-v4.1-flash-ascend910B/HEAD/experiments/operator_optimization/evidence/activation_microarch/default/OPPROF_20261009144644_SOXRTVMQRWFNNDWS/OpBasicInfo.csv> | `[代码]` | **`Current Freq 1800 / Rated Freq 1800` 明写** | 2026-11-04 |
| 13 | <https://raw.githubusercontent.com/chiro2001/deepseek-v4.1-flash-ascend910B/HEAD/reports/scalar-bound-op-audit.md> | `[代码]` | 910B/A3 侧标量受限算子审计（33 KB） | 2026-11-04 |
| 14 | <https://github.com/UsernameFull/kda-ascendc> | `[代码]` | 解析脚本 + 真机采集命令模板；**无原始 CSV** | 2026-11-04 |
| 15 | <https://raw.githubusercontent.com/UsernameFull/kda-ascendc/HEAD/tools/msprof_op_kda.py> | `[代码]` | **`msprof op --aic-metrics=PipeUtilization` 完整命令** | 2026-11-04 |
| 16 | <https://raw.githubusercontent.com/UsernameFull/kda-ascendc/HEAD/tools/parse_msop_pipeutilization.py> | `[代码]` | 可直接复用的 CSV 聚合器 | 2026-11-04 |
| 17 | <https://raw.githubusercontent.com/UsernameFull/kda-ascendc/HEAD/docs/ASCENDC_V1_REFACTOR_PLAN_20260913.md> | `[代码]` | `vector_stall` 散文数字 + 「四项和/墙=1.464」 | 2026-11-04 |
| 18 | <https://www.autodl.com/docs/huawei_ascend/> | `[官方]` | **`昇腾910B2 x 鲲鹏920`，ARM，64 GB/chip** | 2026-11-04 |
| 19 | <https://www.autodl.com/market/list> | `[官方]` | 价格（JS 渲染，取不到） | 2026-11-04 |
| 20 | <https://www.anygpu.cn/910b.html> | `[电商页面]` | `910B1/B2/B3/B4` 算力 414/376/313/280 TFLOPS；**月租 ¥13,200 / ¥15,000（B2，CNY）** | 2026-11-04 |
| 21 | <https://cannjudge.cn/> + `/app.js` + `/js/pages/open.js` | `[官方]`（站点自身） | **反编译得 7 条 API，无调试/自测入口** | 2026-11-04 |
| 22 | <https://www.hiascend.com/developer-program> | `[官方]` | 开发者计划 2026；**积分兑换开发资源（≥1,000~2,000 积分）** | 2026-11-04 |
| 23 | <https://hidevlab.huawei.com/online-develop-intro> | `[官方]` | 昇腾社区「在线开发」落地页；**SPA 1,439 B，内容 `[查不到]`** | 2026-11-04 |
| 24 | <https://www.huaweicloud.com/product/modelarts/standard.html> | `[官方]` | CodeLab「预置免费算力规格」（**未标芯片**） | 2026-11-04 |
| 25 | <https://www.huaweicloud.com/product/modelarts/ascend-cloud.html> | `[官方]` | 昇腾云服务在售 | 2026-11-04 |
| 26 | <https://ascend.developer.huaweicloud.com/home> | `[官方]` | 华为云昇腾专区 | 2026-11-04 |
| 27 | <https://www.huoban.com/news/post/14232.html> | `[博客]` | 免费 Notebook「1 小时/72 小时/2 个/5 GB」——**非官方，当 `[假设]`** | 2026-11-04 |
| 28 | <https://flopper.io/compare/huawei-ascend-910a-vs-huawei-ascend-910b> | `[博客]` | 910A 256 vs 910B 400 TFLOPS（**Cube，非 `V_S`**） | 2026-11-04 |
| 29 | <https://mirrorfrog.com/en/docs/npu/huawei-ascend> | `[博客]` | 910B 280 TFLOPS FP16 / 64 GB HBM2e / 310 W / 7 nm | 2026-11-04 |

---

### 附：本次落盘的本机证据（供复核）

| 路径 | 内容 |
|---|---|
| `ref/research/w571y_910bacc/chiro/` | 从 `chiro2001` 取回的 **46 个 CSV 文件**（覆盖 **7 个独立 OPPROF 采集**；因两种 URL 命名各下了一遍，落盘 13 份 `PipeUtilization.csv`、8 份 `ResourceConflictRatio.csv`、6 份 `OpBasicInfo.csv`）+ 7 份 `*.md`/`*.log`。仓库侧权威计数：`PipeUtilization` **7**、`ResourceConflictRatio` **5**、`OpBasicInfo` **4**、`ArithmeticUtilization` **4**、`Memory/MemoryUB/L2Cache` 各 **7**、`MemoryL0` **6**，全仓 CSV 共 **51** |
| `ref/research/w571y_910bacc/kda/` | 从 `kda-ascendc` 取回的解析脚本、采集脚本、304 KB 计划文档、`docs/artifacts/*.csv` |
| `ref/research/w571y_910bacc/cryspia/` | `install.sh`、`manifest.yaml`、`README.md`、`reports/{PERF,INDEX}*.md`、`harness/aggregate.py` |
| `ref/research/w571y_910bacc/agg.py` | 逐采集聚合脚本（自证主频） |
| `ref/research/w571y_910bacc/final_table.py` | **§6.1.2 / §6.1.3 主表的生成脚本**（sha256 去重 + 拍折算） |
| `ref/research/w571y_910bacc/rcr.py` | **§6.1.6 抢占表的生成脚本** |
| `ref/research/w571y_910bacc/cannjudge_app.js` | `cannjudge` 前端 bundle（API 路由提取依据） |
| `ref/research/w571y_910bacc/anygpu910b.html` | `anygpu` 报价页（GB18030 源） |
| `ref/research/w571y_910bacc/agg.json` | 逐 block 明细（JSON） |
