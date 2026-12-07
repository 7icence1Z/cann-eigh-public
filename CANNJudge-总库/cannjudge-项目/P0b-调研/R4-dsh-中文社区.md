# R4 · 中文开发者社区调研（昇腾 / CANN / Ascend C / 算子竞赛）

- 调研目标：为 CANNJudge「昇腾AI行业创新大赛——2026电力行业算子专场」（CANN 9.0.0 + Ascend 910B + Ascend C）收集中文社区情报；主攻题 eigh（实对称矩阵谱分解），其余 9 题做合格版；本机 Ubuntu 26.04（非官方支持版本）待装 CANN 9.0.0。
- 调研时间：本轮会话（链接与页面内容均为抓取时点快照，可能已变动）。
- 检索通道与覆盖度见第 0 节；**第 0.3 节列出了本轮无法覆盖的通道，请勿把本报告当作"中文社区已穷尽"**。

---

## 0. 调研方法与覆盖度（含局限）

### 0.1 通道可用性实测

| 通道 | 方法 | 结果 | 覆盖度 |
|---|---|---|---|
| **昇腾社区 hiascend.com** | 发现并抓取官方 **`https://www.hiascend.com/llms.txt`**（9.0 MB，26 157 条内容索引，每条带 `llms-content/**.md` 正文镜像）；另直接抓 llms-content markdown | ✅ 最佳通道 | **高**（全站可检索：论坛帖、官方技术文章、案例库、开发文档、赛事页） |
| **CSDN** | `so.csdn.net/api/v3/search` 站内搜索 API | ✅ | **高**（约 90 组查询，去重后数百命中） |
| **掘金 juejin.cn** | `api.juejin.cn/search_api/v1/search`（需带 `aid=2608&uuid=0`） | ✅ | 中 |
| **B 站** | `api.bilibili.com/x/web-interface/search/type` | ✅ | 中 |
| **微信公众号** | 搜狗微信 `weixin.sogou.com/weixin?type=2` | ✅（拿到标题+摘要；正文链接为跳转链） | 中（仅标题/摘要级） |
| **GitCode（赛事官方仓）** | `gitcode.com/api/v5/repos/.../contents` + `raw.gitcode.com` | ✅ | 高（仓库级/文件级） |
| **知乎** | `www.zhihu.com/search`、`api.zhihu.com/search*`、`/api/v4/search_v3` | ❌ **全部 403/400/404**（需登录 Cookie） | **缺失** |
| Bing / 百度 / DuckDuckGo | 网页 + RSS 端点 | ❌ 返回与查询**无关**的结果（本机出口 IP 被降级处理） | **不可用** |
| Gitee 搜索 | — | ❌（与 R1 一致） | 不可用 |

> **† CSDN 链接可靠性说明**：CSDN 站内搜索 API 的 `url` 字段使用的是**作者显示名**（如"未知分类""npu 推理加速技术""神经网络处理单元（npu / ai 加速器）""硬件资源映射与调度优化技术""深度学习""迁移学习"），而不是真实用户名路径，**这类 URL 可能返回 404 或 521**。带 `†` 的条目请改用 **CSDN 站内搜索该文标题**（或按 URL 尾部的文章 ID 检索）取得可用地址。已验证可访问的是路径段为纯 ASCII 的链接（如 `gitblog_00xxx`、`xiujiti6871`、`aimatters` 等）；本报告引用的昇腾社区（hiascend.com）、掘金、GitCode、hidevlab 链接均已 HTTP 校验为 200。

> **重要说明**：主流搜索引擎在本机出口 IP 上返回垃圾结果，因此本报告的"广度"主要来自**各站点自己的站内搜索/官方索引**，而不是全网搜索引擎。这反而是更干净的一手来源，但代价是**无法发现"只有被搜索引擎收录才好找"的内容**。

### 0.2 本轮实际抓取量

- 昇腾社区：全站索引 `llms.txt` 1 份 + 官方正文 markdown **21 篇**（含 CANN 9.0.0 版本说明、CPU 域孪生调试、非对齐系列、Matmul 性能与精度、CATLASS、算子挑战赛 S1/S3/S4/S6/S7/S9 赛季页）。
- CSDN：约 90 组中文查询（赛事/环境/调试/矩阵数值/CANN9 五个批次）。
- 掘金 9 组、B 站 6 组、搜狗微信 7 组查询。
- GitCode 官方竞赛仓目录树遍历 + 关键文件读取。

### 0.3 本轮**未**覆盖（建议后续补）

1. **知乎**：技术上被 403 拦截。知乎上有大量昇腾算子开发问答，建议**人工登录后用知乎 App 搜索**「昇腾 算子」「Ascend C」「CANNJudge」补一轮。
2. **微信公众号正文**：搜狗微信只给标题+摘要；正文需人工点开（且条目为跳转链）。至少 3 篇电力专场相关公众号文值得人工读全文（见 1.1）。
3. **B 站视频内容**：只拿到标题/简介，未观看。`CANN挑战赛赛题解析`（赛题官方解读直播）值得人工看。
4. **付费/下载类 CSDN 资源**（`download.csdn.net` 需积分）未获取内容。
5. 未做 BBS/QQ 群/微信群内情报（不可公开检索）。

---

## 1. 第 1 类：CANNJudge 电力算子赛 / 昇腾算子比赛 —— 参赛经验、题解、讨论帖

### 1.1 本赛事（2026 电力行业算子专场）的公开信息

| # | 标题 | 链接 | 可信度 |
|---|---|---|---|
| 1 | 报名征集 \| 昇腾AI行业创新大赛——2026电力行业算子专场 | 搜狗微信条目（公众号原文，见下"说明"） | **官方**（赛事公众号） |
| 2 | 挑战电力难题，昇腾AI行业创新大赛——2026电力行业算子赛即日启动！ | 搜狗微信条目 | **官方**（公众号） |
| 3 | 挑战电力难题，昇腾行业创新大赛——2026 电力行业算子赛即日启动，总奖金19万！ | https://blog.csdn.net/未知分类/article/details/166599696 † （CSDN 转载；用站内搜"电力行业算子专场"可得可用 URL） | 社区（转载官方通稿） |
| 4 | 填补"最后一公里"：当昇腾 CANN 遇见电力 AI，自主创新算力底座翻开新篇章 | 搜狗微信条目 | **官方**（公众号） |

**要点（社区/官方通稿口径，可与已知 README 交叉印证）**：

- 主办：全球计算联盟（GCC）、CANN 开源社区 + 多家能源与科技企业联合主办；技术支撑为 CANN 框架与**电力 SIG 生态**。
- 赛程：线上预赛至 **2026-11-06**，线下决赛 **11-15 广州**；**1–3 人组队，每人仅可加入一支队伍**。
- 定位：电力场景下的 AI 算子开发与性能优化，强调「算子适配 / 性能调优 / 开源共享 / 产业落地」。
- 第 4 条给出**电力行业的业务语境**：针对**电磁暂态、机电暂态**等复杂物理过程开发**高精度仿真算子**，基于昇腾 NPU 通过**内存访问优化 + Kernel 融合**提速。→ 这条解释了本场 10 题的行业来源（电力系统仿真/状态估计/潮流计算一类数值计算），**强化了"实对称矩阵谱分解 eigh 是电力数值计算刚需"的判断**。

> 说明：搜狗微信返回的是 `weixin.sogou.com/link?url=...` 跳转链，时效性有限。建议人工在微信内以关键词「昇腾AI行业创新大赛 电力行业算子专场」搜公众号原文并保存全文（文字量应远大于摘要）。

### 1.2 CANNJudge 平台的**判分与提交规则**（★ 直接决定战术）

| # | 标题 | 链接 | 可信度 |
|---|---|---|---|
| 1 | **CANN预选赛开发说明** | https://blog.csdn.net/gitblog_00017/article/details/153543068 | 社区（镜像官方说明，内容具体、可交叉验证） |
| 2 | CANN江山赛区决赛算子开发指南 | https://blog.csdn.net/gitblog_00156/article/details/153247703 | 社区 |
| 3 | CANNJudge 算子竞赛全流程指南：从入门到精通 | https://blog.csdn.net/gitblog_00467/article/details/152189083 | 社区 |
| 4 | CANNJudge 算子提交 Skill（cann-learning-hub） | https://blog.csdn.net/gitblog_00410/article/details/143789539 | 社区（镜像官方仓 README） |
| 5 | 3步掌握 CANNJudge 算子竞赛：自动化工具全攻略 | https://blog.csdn.net/gitblog_00277/article/details/151745652 | 社区 |
| 6 | 5个实战技巧：在 CANNJudge 算子竞赛中脱颖而出 | https://blog.csdn.net/gitblog_01128/article/details/153301497 | 社区 |

**要点（极重要）**：

- **计分公式**：**所有测试用例必须全部通过方可计分**；单用例得分基于**相对最优性能的比值（对数公式）**；最终得分为各用例得分**均值**；**同分时按提交时间先后排序**。→ 结论：**(a) 正确性/泛化性是 0/1 门禁，不是加分项；(b) 性能只需"稳定优于基线"；(c) 早提交有实际价值（同分看时间）。**
- **评分机制是"延迟评分"**（复旦校内赛复盘明确指出）：因此要**削减固定开销、精简结构**，必要时做 **AIV 核专用优化**。
- **提交结果状态类型**：全部通过 / 编译失败 等；评估指标为 **精度比例（precision_ratio）+ 执行时间**。
- **泛化算子设计五维**：**Shape / Dtype / 属性 / 对齐 / 边界**——这是合格的判定维度，也是"泛化性红线"的具体化。
- **精度要求**：float16 / float32 各有容差（具体容差以本题题面为准）。
- 工具链：RSA 安全登录；CLI / Python API / 示例脚本三种接入；另有第三方 `cannjudge-submit` 自动化工具（RSA + 一键提交 + 状态监控）。

### 1.3 历届昇腾算子挑战赛**复盘与获奖者经验**（最有价值的软情报）

| # | 标题 | 链接 | 可信度 |
|---|---|---|---|
| 1 | 昇腾AI原生创新算子挑战赛（S1赛季）**复盘 - Addcmul 算子** | https://blog.csdn.net/xiujiti6871/article/details/139366083 | 个人（**参赛者本人复盘**） |
| 2 | 同上 - **LpNormV2 算子**（编译复杂度、属性配置） | https://blog.csdn.net/xiujiti6871/article/details/139365387 | 个人 |
| 3 | 同上 - **InstanceNorm 算子**（算法公式 + 广播逻辑 + 代码示例） | https://blog.csdn.net/xiujiti6871/article/details/139362890 | 个人 |
| 4 | 同上 - **MseLossGrad 算子**（正/反向公式推导） | https://blog.csdn.net/xiujiti6871/article/details/139365608 | 个人 |
| 5 | **边学边赛拿冠军！北邮学子勇夺昇腾AI原生创新算子挑战赛金奖** | https://blog.csdn.net/aimatters/article/details/139811352 | 官方（昇腾社区「AI研习社」栏目转载） |
| 6 | **自学 1 个月拿金奖！北交大学子分享昇腾AI原生创新算子挑战赛金奖之路** | https://blog.csdn.net/aimatters/article/details/142924209 | 官方 |
| 7 | **从小白到大赛金奖，西工大学子勇闯算子开发探索之路** | https://blog.csdn.net/aimatters/article/details/143042002 | 官方 |
| 8 | 昇腾AI原生创新算子挑战赛（S1/S2/S3/S4/S6/S7/S9 赛季）官方页 | https://www.hiascend.com/developer/ops ；赛季页例：S9 https://www.hiascend.com/developer/contests/details/41ffbad2024e4ccfa43520c57ffa7b9e ；S7 https://www.hiascend.com/developer/contests/details/769391f54a104a349b3d1b1e72035388 ；S6 https://www.hiascend.com/developer/contests/details/4252afe2506e4f6eaa5cdf6696afadbf ；S4 https://www.hiascend.com/developer/contests/details/05fe075a8736450ca6e55eefadd53606 ；S3 https://www.hiascend.com/developer/contests/details/52d7b02fc84d4afaac45ce652b155772 | **官方** |
| 9 | 从 CANN 算子天梯赛看算子开发与性能调优的实战方法论 | https://blog.csdn.net/未知分类/article/details/165649970 † | 社区 |
| 10 | CANN 算子天梯赛：**Sobel 与 Slice 算子性能优化实战** | https://blog.csdn.net/npu推理加速技术/article/details/165650003 † | 社区 |
| 11 | CANN 算子天梯赛 2026（赛制：按月结算、fusion/cube 两类、奖金系数 1.0–5.0） | https://blog.csdn.net/未知分类/article/details/155180385 † | 社区 |
| 12 | 2026 CANN 算子挑战赛（江山赛区）：31 支队伍、85 名获奖者；依托 `cann-ops-competitions` 仓 | https://blog.csdn.net/gitblog_00031/article/details/153544367 | 社区 |
| 13 | CANN 复旦校内赛个人提交（**基于 Ascend 910B**：Addcmul/ClipByValue/Lerp，多核并行、UB 双缓冲、DMA 访存优化、精度对齐、Tiling、**AIV 核专用优化**） | https://blog.csdn.net/gitblog_00406/article/details/153678500 | 个人 |
| 14 | CANN 复旦赛梁思齐 算子实现（同题，**强调固定开销削减、结构精简**） | https://blog.csdn.net/gitblog_00891/article/details/153679085 | 个人 |
| 15 | CANN 复旦赛杨礼嫣 算子实现（Host 侧形状判断与广播、32B 对齐、尾块、int8/half 转换） | https://blog.csdn.net/gitblog_00857/article/details/152298623 | 个人 |
| 16 | CANN 挑战赛赛题解析：昇腾算子开发与性能调优实战指南（TBE-DSL/TIK 选型、数据搬运分层、双缓冲、精度对齐、**tiling 优化与常见报错避坑**） | https://blog.csdn.net/未知分类/article/details/165646317 † | 社区 |
| 17 | CANN 挑战赛赛题解析（B 站官方直播录像：五大赛区题目解读专场） | http://www.bilibili.com/video/av117246399614675 | **官方**（B 站官方号） |
| 18 | CANN 算子挑战赛参赛作品（Addcmul/ClipByValue/Lerp 技术方案：多核并行调度、Tiling、广播、多精度、UB 容量适配、溢出防护、动态核数分配） | https://blog.csdn.net/npu推理加速技术/article/details/153677907 † | 社区 |
| 19 | CANN 算子挑战赛 Erf 赛题（**float32 双万分之一精度约束**、多维张量、非对齐内存） | https://blog.csdn.net/npu推理加速技术/article/details/153542708 † | 社区 |
| 20 | 2026 华为算法挑战赛（CANN 赛道）/ 算子天梯赛 / 华为 ICT 大赛昇腾 AI 算子开发赛道（赛历情报） | https://blog.csdn.net/迁移学习/article/details/164395414 † | 社区 |

**要点汇总（可直接指导战术）**：

1. **获奖者路径都是"零基础 → 2 个月/1 个月拿金奖"**（北邮 0xCCCCCCCC 两个月夺首届冠军；北交大肖勋鹏自学 1 个月拿 S2 基础算子开发金奖）。→ **本队时间投入是充裕的，瓶颈不在学习曲线而在工程正确性。**
2. **最强实操洞察（天梯赛 Sobel/Slice 复盘原文）**：**"性能瓶颈主要在于数据搬运而非计算，核心优化路径是降低访存次数、重叠 DMA 与计算、合理切分数据以适配 AI Core"**。→ 对 eigh 意味着：**Jacobi 旋转的算力不是瓶颈，把矩阵块搬进搬出 UB 的访存是瓶颈**；设计时应优先保证"**每搬入一次数据做尽可能多的旋转**"。
3. **同一洞察的另一表述（CSDN 调优实战）**：**"60% 以上性能问题源于内存子系统"**。两条独立来源互相印证，可信。
4. **CANNJudge 延迟评分机制**（复旦赛复盘）：**削减固定开销、精简结构、AIV 核专用优化**——即"少一次 kernel 启动、少一次同步、少一层包装"都能直接换分。
5. 上述复盘的算子都是 **element-wise / reduce / norm 类**（Addcmul、LpNormV2、InstanceNorm、MseLossGrad、ClipByValue、Lerp、Erf、Sobel、Slice、HardSwish）——**中文社区公开的竞赛复盘里没有任何一个是矩阵分解类**。

---

## 2. 第 2 类：Ascend C 算子开发实战经验

### 2.1 CPU 域孪生调试（本队无 910B 的主力验证手段）★★

| # | 标题 | 链接 | 可信度 |
|---|---|---|---|
| 1 | **一文掌握 Ascend C 孪生调试** | https://www.hiascend.com/developer/techArticles/20231215-2 | **官方**（昇腾社区官方技术文章） |
| 2 | **CPU 域孪生调试**（CANN 程序员指南章节） | https://www.hiascend.com/document/detail/zh/canncommercial/latest/programug/Ascendcopdevg/atlas_ascendc_10_0073.html | **官方**（开发指南） |
| 3 | 一文掌握 Ascend C 孪生调试（掘金版） | https://juejin.cn/post/7311602698712596531 | 社区（官方文转载） |
| 4 | 2023·CANN 训练营：**使用启智 NPU 资源搭建 AscendC 算子 NPU 开发调试环境** | https://juejin.cn/post/7288238840459608104 | 个人（含"CPU 侧先调，单算子 API/模型方式仍需真实 NPU"的边界说明） |
| 5 | CANN 算子功能调试指南（CPU 域孪生 + NPU 域上板 + 典型问题排查） | https://blog.csdn.net/gitblog_00143/article/details/147366994 | 社区 |
| 6 | Ascend C 调试工具 asc-tools 四大组件（**CPU Debug（CPU 域孪生调试）**、NPU Check、Msobjdump、Show Kernel Debug Data） | https://blog.csdn.net/gitblog_00015/article/details/137910205 | 社区 |
| 7 | 在**云主机**（无 NPU）编译并通过 Ascend C 算子开发能力认证（中级）全流程 | https://blog.csdn.net/m0_61788919/article/details/155191248 | 个人（**无卡开发路线实证**） |

**要点（可直接落成脚本）**：

- **概念**：孪生调试 = CPU 域模拟 NPU 域。**同一份 kernel 源码**，走 GCC 编译 → CPU 域二进制（gdb 可调）；走毕昇编译器 → NPU 域二进制（msprof 采集）。**CPU 域定位逻辑错误/内存错误等功能问题；NPU 域定位性能与同步问题。**
- **NPU 域再分两种**：**NPU 域仿真调试**（依赖 model 仿真器，**不需要真实 NPU**）与**上板调试**（需要真实 NPU）。→ 本队除了 CPU 域，还有"仿真"这一档可用。
- **编译命令（官方）**：
  ```
  cmake -B build -DCMAKE_ASC_RUN_MODE=cpu -DCMAKE_ASC_ARCHITECTURES=dav-2201
  ```
  代码侧需 `#ifdef ASCENDC_CPU_DEBUG` + `#include "cpu_debug_launch.h"`（bisheng 在 CPU 调试模式下转义 `<<<>>>`）。可执行文件形如 `add_custom_cpu`。
  ⚠️ **`dav-2201` 是文档示例值**；910B 的对应架构号需按实际芯片确认（社区多处以 `dav-2201` 指代 910B/Atlas A2）。
- **CPU 域下 gdb 是多进程调试**（每个核拉起独立子进程）：
  - 只调一个子进程：`set follow-fork-mode child` → `r` → `break file:line`。**涉及核间同步的算子不能用此法**（其余子进程与主进程会继续跑到退出）。
  - **调多个子进程（核间同步必须用）**：`set detach-on-fork off` → `catch fork` → `r` → `info inferiors` → `inferior N`（**N 是进程序号不是 PID**）→ 打断点调试；遇到同步阻塞可切回主进程继续 fork。
  - 子进程数量：**耦合架构每 AI Core 1 个；分离架构默认每 AI Core 3 个（1 Cube + 2 Vector）**。
- **printf 调试**：NPU 模式下不支持打印语句，必须用宏隔离：
  ```c
  #ifdef __CCE_KT_TEST__
    printf("xLocal size: %d\n", xLocal.GetSize());
  #endif
  ```
- **CPU 域的 acl 限制（重要）**：**CPU 域不支持用户自行链接 `ascendcl` 库**。有实际实现的白名单：`aclDataTypeSize`、`aclFloat16ToFloat`、`aclFloatToFloat16`、`aclrtMalloc/Free`、`aclrtMallocHost/FreeHost`、`aclrtMemset(Async)`、`aclrtMemcpy(Async)`、`aclrtMemcpy2d(Async)`、`aclrtCreateContext/DestroyContext`；**全部 profiling 接口（aclprof\*）被"打桩"**，`aclInit/Finalize`、`aclrtSetDevice`、`aclrtCreateStream*`、`aclrtSynchronizeStream` 等被桩化。→ **本队所有 profiling 只能在云上 910B 做，本机 CPU 域拿不到性能数字。**
- **官方调试样例**：CPU 域用 `AddCustomSample/KernelLaunch`（内核调用符方式，CPU 调测**仅适用于内核调用符调用算子的程序**）；上板打印用 `AddCustomSample/FrameworkLaunch`（aclnn 单算子调用）。
- **上板数据打印（NPU 域）**：`export ACL_DUMP_DATA=1` + `acl.json`（`dump_path`/`dump_mode`/`dump_debug:off`/`dump_op_switch:on`）+ 在 `op_kernel/CMakeLists.txt` 首行加 `add_ops_compile_options(ALL OPTIONS -DASCENDC_DUMP)`，然后调用 `DumpTensor(tensor, desc, dataLen)` / `PRINTF("fmt %d", x)`。每个 block 的 dump 前有 **DumpHead（32 字节）**、每次 Tensor 前有 **DumpTensorHead（32 字节）**，含 `block_id` / `total_block_num` / `block_remain_len` / `block_initial_space` / `magic`。
- **经典定界样例（官方）**：`InitBuffer` 传入长度错误 → `Assertion 'false && "check vadd instr failed"'`；gdb `f 5` + `p TILE_LENGTH`（=128）对比 `p xLocal`（dataLen=128 字节 = 64 个 half）→ 立刻定位到 buffer 长度不匹配。**这套"断言 → 回去查 InitBuffer 长度/对齐"的反射，对 eigh 的自研 UB 划分会反复用到。**
- **官方给出的六步定界法（Matmul 精度案例，可套用到 eigh）**：① CPU 域跑出报错 → ② 查 Tiling 是否被改/是否合法 → ③ **屏蔽 Vector 只留 Matmul API 定界** → ④ 单核执行验证 → ⑤ 排查 API/模板约束 → ⑥ 检查 golden 脚本（golden 必须与 kernel 逻辑同步）。
- **单核定界技巧**：`ICPU_RUN_KF(op, blockDim=1, ...)` 配合 Tiling `SetDim(2)`；更彻底可让 `BlockIdx != 0` 的 AIV 直接 `return` 并 `SetDim(1)`。

### 2.2 环境搭建（含**非 Ubuntu 22.04 官方支持系统**的实证）★

| # | 标题 | 链接 | 可信度 |
|---|---|---|---|
| 1 | **CANN 9.0.0 版本说明** | https://www.hiascend.com/document/detail/zh/canncommercial/latest/releasenote/release-notes.md | **官方**（最权威的 OS 支持依据） |
| 2 | **CANN 算子测试挑战赛提交**——基于 **CANN 9.0.0 + Ubuntu 24.04 + g++ 13.3.0** 完成算子包编译/安装/ACLNN 测试/gcov 覆盖率 | https://blog.csdn.net/gitblog_00339/article/details/143531701 | 个人（**CANN 9.0.0 在 Ubuntu 24.04 上跑通的实证**） |
| 3 | **asc-tools Dev Container 实战指南：在 Ubuntu 24.04 容器中搭建 AscendC NPU 算子开发环境**（Docker+buildx、驱动只读挂载、CANN 包容器内安装、VS Code 七步启动） | https://blog.csdn.net/神经网络处理单元（npu / ai 加速器）/article/details/159981799 † | 社区（**容器化绕过宿主 OS 限制**的方案） |
| 4 | CANN 版本为 8.0.RC1.alpha002 安装指南（**原生创新算子挑战赛**环境搭建：CANN 软件 + cmake + 环境变量 + AddKernelInvocation 样例） | https://blog.csdn.net/qq_45257495/article/details/137335536 | 个人（历史赛季参赛者的环境贴） |
| 5 | CANN 训练营环境搭建：从零开始构建 Ascend C 开发环境（解决依赖冲突、权限、版本兼容） | https://blog.csdn.net/m0_46721576/article/details/155531209 | 社区 |
| 6 | 搭建第一个 CANN 开发环境：**避坑指南**（库文件缺失、Python 导入失败、版本不匹配） | https://blog.csdn.net/qq_41397792/article/details/153776541 | 社区 |
| 7 | Ascend C 算子**编译部署全流程：配置、编译、安装避坑指南**（CANN 路径错误、权限不足、算子找不到） | https://blog.csdn.net/2401_89199769/article/details/153888076 | 社区 |
| 8 | 在**启智社区 910B** 环境编译自定义 Ascend C 算子（**ld 找不到、cmake 配置错误**，算子注册成功） | https://blog.csdn.net/skywalk8163/article/details/151293574 | 个人 |
| 9 | CANN 安装失败，提示 `./toolkit/scripts/install.sh 没有那个文件或目录` → **`export USER=root`** | https://blog.csdn.net/weixin_50005386/article/details/134477930 | 个人（**root 用户安装的经典坑**） |
| 10 | Ascend C 异构编程环境搭建全流程指南 | https://juejin.cn/post/7587263750249431091 | 社区 |
| 11 | 告别迷茫：Ascend C 开发环境搭建全攻略（VSCode 版） | https://blog.csdn.net/weixin_71147864/article/details/154958202 | 社区 |
| 12 | 深入 Ascend C（二）：**在无昇腾硬件环境下**搭建开发环境 + 向量加法与 GEMM 实战 | https://blog.csdn.net/2501_94614717/article/details/155863697 | 社区（**无卡开发路线**） |
| 13 | OrangePi AIpro（310B4）Ascend C 算子开发环境搭建（**内置 CANN 7.0 不支持，需换 8.0.RC3.alpha002**；配置环境变量、装依赖、装 Toolkit） | https://blog.csdn.net/luoganttcc/article/details/144906133 | 个人（**版本必须匹配**的教训） |
| 14 | rk3588 安装 CANN 社区版（**实测 7.0.1 aarch64.run 可装、8.1.RC1 有兼容性问题**） | https://blog.csdn.net/神经网络处理单元（npu / ai 加速器）/article/details/148459572 † | 个人 |
| 15 | ASCENDC 算子开发入门笔记 / AscendC 从入门到精通系列（二）Kernel 直调、（三）自定义算子工程 | https://juejin.cn/post/7287564299157143586 · https://juejin.cn/post/7434811121510809611 · https://juejin.cn/post/7435081815701143571 | 社区 |

**要点（针对本队 Ubuntu 26.04）**：

- **官方立场（必须写进风险登记）**：CANN 9.0.0 版本说明中，OS 兼容性**新增项**只有 veLinux 2.0、Alinux 3、**Ubuntu 22.04.5（且仅限 Atlas 200T A2 Box16）**、UOS V25（6.6 内核）、AntOS（6.6 内核）、CTyunOS4-25.07。**全文没有 Ubuntu 24.04，更没有 Ubuntu 26.04**；全文未出现"910B"字样（只有 Atlas A2/A3 系列、Atlas 350 等产品名）。→ **"Ubuntu 26.04 + CANN 9.0.0" 属官方完全未覆盖组合，不能引用任何官方文档作为支持依据。**
- **但社区有 Ubuntu 24.04 跑通 CANN 9.0.0 的实证**（第 2 条：9.0.0 + Ubuntu 24.04 + g++ 13.3.0，完成算子包编译/安装/ACLNN 测试）。→ Ubuntu 24.04 与 26.04 的内核/glibc 差异是主要变量，**24.04 的成功不能直接外推到 26.04**。
- **推荐的降险路线（社区共识）**：**容器化**（第 3 条：asc-tools Dev Container，Ubuntu 24.04 容器 + 驱动只读挂载 + CANN 包在容器内安装），或**在非官方系统上只做编译/CPU 域调试，把真机运行交给云 910B**（第 12 条 + 第 8 条路线）。
- **安装方式**：CANN 9.0.0 新增 **apt / pip** 安装（共 conda/yum/apt/pip 四种），一站式下载安装把部署时长从 **2h 压到 45min**——**对非官方 OS 的依赖问题是明显利好**（apt 方式更容易处理系统依赖）。
- **多版本/可维护**：`--install-path=/home/custom_path` 支持自定义路径，`./<subpkg>.run --upgrade` 支持子包独立升级；`ascend-cann-toolkit 9.0.0` 与 `ascend-cann-ops 9.0.0` 是两个组合包。
- **常见坑清单**：root 用户安装需 `export USER=root`；`ld` 找不到（库路径/环境变量）；cmake 配置错误；CANN 路径错误；权限不足；"算子找不到"（注册/OP 库安装）；Python 导入失败（版本不匹配）；依赖冲突。**版本必须严格按芯片与 CANN 配套表选**（OrangePi 与 rk3588 两个案例都因版本不匹配失败）。

### 2.3 精度调试、编译坑与官方案例库

| # | 标题 | 链接 | 可信度 |
|---|---|---|---|
| 1 | **揭开算子精度调试黑箱，MindStudio 算子工具助力开发效率大幅提升**（msDebug + msSanitizer） | https://www.hiascend.com/developer/techArticles/20250820-1 | **官方** |
| 2 | **Ascend C 常见问题案例：含有 Matmul 高层 API 的算子精度问题** | https://www.hiascend.com/developer/techArticles/20250107-1 | **官方**（★ 精度问题总清单） |
| 3 | 昇腾社区**案例库**（584 条 `caselibrary` 与 312 条 `topic_*` 故障案例，可全文检索） | 入口 https://www.hiascend.com/document/caselibrary ；例：msDebug 在容器中调试失败提示需装 HDK 驱动包 https://www.hiascend.com/document/caselibrary/detail/atlasopdev_0006 ；示例：使用 msProf 做算子仿真调优时报错 161001 https://www.hiascend.com/document/caselibrary/detail/topic_0000002517601046 | **官方** |
| 4 | 深入解析 Ascend C 算子开发中的精度问题及调试方法——基于 LeakyRelu 的调试实践（CPU 域验证 + gdb 单步 + printf） | https://blog.csdn.net/qq_38334677/article/details/142501824 | 社区 |
| 5 | Ascend C 算子调试与精度调优实战技巧（Pow 算子全流程 + Ascend Debugger + msprof） | https://blog.csdn.net/m0_37613794/article/details/155468258 | 社区 |
| 6 | 2025 年 CANN Ascend C 算子开发认证实战：**基于 Ascend 910B 的 Sigmoid 算子**实现与调试（Tiling、内存管理、NPU/CPU 双模调试、**牛顿迭代提升倒数精度**） | https://blog.csdn.net/神经网络处理单元（npu / ai 加速器）/article/details/157745598 † | 社区（**910B + 双模调试实操**） |
| 7 | Ascend C 算子调试与验证全攻略：从断点调试到精度对齐（acl_debug + msprof + CPU 参考实现比对） | https://blog.csdn.net/2501_93917633/article/details/155244792 | 社区 |
| 8 | CANN 算子开发实战（三）：约束与精度排查（`ASCEND_GLOBAL_LOG_LEVEL` / `ASCEND_SLOG_PRINT_TO_STDOUT`） | 见报告 2.4 第 2 条同源 | 官方 |
| 9 | 昇腾 CANN 训练营-算子开发-Ascend C-**Mmad 算子迁移**（分离架构 tiling 数据搬运划分；**环境配置、权限、编译错误**） | https://blog.csdn.net/anlu0/article/details/148253277 | 个人 |
| 10 | ATB 算子编译报错：**undefined symbol with cxx11 ABI 不匹配**问题定位与解决 | https://www.hiascend.com/developer/techArticles/20260604-7 | **官方** |

**要点（精度与编译坑）**：

- **AiCore Error 的四大常见原因（官方归纳）**：① **地址未 32B 对齐**；② 地址越界/非法读写；③ 核内/核间竞争；④ Ascend C API 使用不当。
- **官方真实案例（对 eigh 极有警示）**：Tbuf 划分时先划 4B 给 `reduceSumLocal`，再划 32B 给 `labelOneHotLocal` → **localTensor 地址 = 164，非 32B 对齐 → AiCore Error**；msSanitizer 直接报「UB 非对齐，发生在 0 核、1 核，代码第 109 行」。→ **eigh 里 UB 要同时放矩阵块、旋转参数、累加器，Tbuf 划分顺序/对齐是头号踩坑点。**
- **工具链命令**：
  - `msSanitizer`：内存检测（非法读写、多核踩踏、**非对齐访问**、泄漏、非法释放）、**竞争检测（核内/核间，含流水间与流水内）**、未初始化检测。编译**和链接**都要加 `-g --cce-enable-sanitizer`；运行 `mssanitizer <算子执行程序>`。
  - `msDebug`：行断点、打印寄存器/Local Memory/Global Memory、单步（step-over/step-in/finish）、设备信息查询、**核切换**。编译加 `-g -O0`；运行 `msdebug ./<可执行文件>`；命令 `b file:line` / `r` / `n` / `p <var>`。
  - 注：msDebug 在**容器**中调试可能报"需安装 HDK 驱动包"（案例库 `atlasopdev_0006`）——本队若走容器路线要预留此项。
- **日志开关**：`export ASCEND_GLOBAL_LOG_LEVEL=1`、`export ASCEND_SLOG_PRINT_TO_STDOUT=1`；日志中搜 `MatmulTiling` 可打印全部 `TCubeTiling` 字段（M/N/Ka/Kb/singleCoreM/N/K/baseM/N/K/depthA1/depthB1/stepM/stepN/usedL1Size/usedL0CSize/usedUBSize…）。
- **Buffer 硬约束（自研 UB/L0/L1 分配时的边界）**：`usedCoreNum <= aiCoreCnt`；`baseM*baseK*sizeof(A)*dbL0A < l0a_size`；`baseN*baseK*sizeof(B)*dbL0B < l0b_size`；`baseM*baseN*4*dbL0C < l0c_size`；`baseN*sizeof(Bias) < biasT_size`；`depthA1=stepM*stepKa*db`、`depthB1=stepN*stepKb*db`（`db=1` 关 L1 双缓冲，`2` 开）。**baseM/baseN 按 16 元素对齐；baseK 按 C0_size 对齐（half/bf16=16、float=8、int8=32、int4=64）。**
- **Matmul 高层 API 的 8 条精度/失败问题清单（官方原文，表格化）**：

  | 现象 | 根因 | 解决 |
  |---|---|---|
  | CPU 域断言 `isTransposeB <= B_TYPE::isTrans` | MatmulType 未声明 B 的 `isTrans`，却 `SetTensorB(gmB,true)` | 二者保持一致 |
  | 融合算子比对失败（error ratio 0.4517，tol 1e-4） | **Vector 侧** LeakyRelu 的 alpha 0.1 与 golden 的 0.001 不一致（非 Matmul） | 屏蔽 Vector 只留 Matmul + 同步改 golden → 0.0000，定界成功 |
  | 多核大量输出 0（error ratio 0.8750），单核正确 | `offsetC` 写错 | 改为 `mCoreIndx*tiling.N*tiling.singleCoreM + nCoreIndx*tiling.singleCoreN` |
  | 多核小偏差（error ratio 0.0010），单核正确 | 尾核未 `SetTail` 或 tail 取值不对 | `tailM = min(tiling.M - mCoreIndx*singleCoreM, singleCoreM)` 后 `SetTail` |
  | 执行失败 | Bias 不支持 int8_t | 按 MatmulType 的 POSITION/CubeFormat/TYPE 组合排查 |
  | 执行失败 | MDL 模板下调 `IterateBatch`（仅 Norm 支持） | 遵守接口约束 |
  | 比对失败 | 使能 `doMTE2Preload` 但 K 方向非全载 | 满足模板约束 |
  | 比对失败（假故障） | golden 与 kernel 逻辑不一致（含已注释的算子） | golden 必须同步；复杂逻辑优先查 golden |

- **C++ ABI 坑**：ATB 算子编译报 `undefined symbol with cxx11 ABI 不匹配`（官方技术文章 20260604-7）——自研工程链接第三方库时注意 `_GLIBCXX_USE_CXX11_ABI`。

### 2.4 性能调优

| # | 标题 | 链接 | 可信度 |
|---|---|---|---|
| 1 | **基于 Ascend C 的 Matmul 算子性能优化最佳实践** | https://www.hiascend.com/developer/techArticles/20240816-1 （掘金版 https://juejin.cn/post/7425890090431660068） | **官方** |
| 2 | **Matmul 高阶 API 使能 L2 Cache 切分** | https://www.hiascend.com/document/detail/zh/canncommercial/latest/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_10012.html | **官方**（样例 https://gitcode.com/cann/asc-devkit/tree/9.0.0/examples/01_simd_cpp_api/03_libraries/00_matrix/matmul_l2cache） |
| 3 | **多核非对齐切分** | https://www.hiascend.com/document/detail/zh/canncommercial/latest/programug/Ascendcopdevg/atlas_ascendc_10_10014.html | **官方** |
| 4 | **非对齐场景**（CANN 编程指南，对齐硬约束与 4+3 种处理手法） | https://www.hiascend.com/document/detail/zh/canncommercial/latest/programug/Ascendcopdevg/atlas_ascendc_10_0034.html | **官方** |
| 5 | **如何高效处理 Ascend C 非对齐数据？优化技巧全解析**（DataCopyPad） | https://www.hiascend.com/developer/techArticles/20250627-1 | **官方** |
| 6 | 非对齐场景减少无效数据的搬运（`PaddingMode::Compact`，192B→160B；**仅 Atlas 350**） | https://www.hiascend.com/document/detail/zh/canncommercial/latest/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_00017.html | **官方** |
| 7 | 连续非对齐场景优化（`LoadUnAlignPre`/`StoreUnAlignPost` 必须移出 for 循环；RegBase 方向） | https://www.hiascend.com/document/detail/zh/canncommercial/latest/programug/Ascendcopdevg/atlas_ascendc_best_practices_10_00025.html | **官方** |
| 8 | Ascend C 算子性能优化实用技巧 05——**API 使用优化**（TPipe 在 kernel 类外创建、TQueBind 内存复用、SetMaskCount 开 Counter 模式、Matmul 使能 AtomicAdd、合理使用归约指令） | https://blog.csdn.net/m0_71340392/article/details/143798123 | 官方（昇腾社区号） |
| 9 | Ascend C 算子性能调优实战：**当计算耗时超过基线时该怎么办**（60% 以上性能问题源于内存子系统 + msprof 四层优化体系） | https://blog.csdn.net/weixin_39450680/article/details/155949649 | 社区 |
| 10 | 基于 Ascend C 的 **FlashAttention 反向融合算子**性能优化最佳实践（典型场景 ~4× 提升） | https://juejin.cn/post/7379147394755018792 | 官方（转载） |
| 11 | Ascend C 算子开发全流程实战（**Matmul 分核优化与大包搬运**） | https://blog.csdn.net/qq_61024956/article/details/154385967 | 社区 |
| 12 | 我的第一个昇腾 CANN 算子：Transpose 迭代优化达到 **82% 峰值算力利用率**（数据分块、流水线并行、L0 缓存访存优化） | https://blog.csdn.net/2302_80329073/article/details/154355927 | 个人 |
| 13 | Ascend C 算子开发中的内存优化：**UB Buffer 融合**提升性能 | https://blog.csdn.net/qq_38334677/article/details/142502746 | 社区 |

**要点（性能方法论，可按序执行）**：

1. **先定瓶颈再动手**：看 `aicore_time`、`aic_mte2_ratio`（搬运流水占比）、`aic_mac_ratio`（Cube 利用率）。**MTE2 占比 97%~99% 即判定 MTE2 Bound**——这是最常见的起点。
2. **多核切分**：`blockDim` 设为物理核数（案例 20）；Tiling 侧 `usedCoreNum` 按 **AIV 核数**设置（分离架构 AIC:AIV=1:2，故 20→40），用 `MultiCoreMatmulTiling::SetDim`。收益 ≈ 最大核数/当前核数（实测 **4.75×**）。耦合架构下 `SetDim` 与 `SetBlockDim` 一致。
3. **基本块选择准则 = 计算访存比最大**：fp16 下 Cube 每 cycle 算 16×16×16，cycle 数 ≈ `baseM*baseN*baseK/4096`；访存 ≈ `(baseM*baseK + baseN*baseK)*2` 字节；取比值最大者。用 `SetFixSplit(baseM, baseN, -1)` 让框架求 baseK。
4. **对齐硬约束**：`DataCopy` 搬运长度与 UB 起始地址必须 **32B 对齐**；Vector 计算起始地址通常也要 32B 对齐。ND+float 输出时搬出偏移为 `baseN*4` 字节，需满足 **512B 对齐**（故 baseN 取 128 或 256）。UB 数据块单位 `dataBlock = 32B`。
5. **L2 Cache 切分**：数据总量 > L2（案例 192MB）时启用；L2 纯读带宽约为 GM 的 **3~4 倍**；判据 `GetTotalSize(...) <= L2_TILE_THRESHOLD`；配合**拖尾最小化**与**错位分核**（沿对角线分配，减少多核同地址冲突）。收益 -7.1% 总时间 / -10.7% MTE2。
6. **双缓冲/流水**：由 Tiling 的 `db` 控制 L1 double buffer；CATLASS 侧对应 `preloadStages/l1Stages/l0AStages/l0BStages/l0CStages` 与 `ubStages=2`。
7. **大包搬运**：模板参数追加 `CFG_MDL`，一次搬多个基本块进 L1 → MTE2 808→591us（**-27%**），带宽 2491→3406 GB/s（**+36%**），`aic_mac_ratio` 达 80%+。
8. **非对齐（910B 可用 DataCopyPad）**：官方明确 **Atlas A2 训练系列（即 910B）支持 `DataCopyPad`**（不支持的是 Atlas 推理系列/Atlas 训练系列）。`DataCopyExtParams.blockLen` 单位 **Byte**，`srcStride/dstStride` 在 GM 侧单位 **Byte**、在 VECIN/VECOUT 侧单位 **dataBlock(32B)**；`DataCopyPadExtParams<T>` 的 `leftPadding/rightPadding` 单位**元素个数**。L→G 搬出无需 ExtParams（blockLen=47 时框架自动补 17B 假数据并在落 GM 时丢弃）。**若不能用 DataCopyPad**：搬入冗余参与计算 / mask 掩掉 / `Duplicate` 逐行清零 / 高阶 API `Pad`；搬出用 `UnPad`（需传 tiling）/ `GatherMask` / 带冗余搬出 + `SetAtomicAdd`…`DisableDmaAtomic()`。目的地址重叠须 `PipeBarrier<PIPE_MTE3>()`。
9. **多核尾块**：`matmulObj.SetTail(tailM, tailN)`，**必须在 `Iterate`/`IterateAll` 之前调用**（样例 `examples/01_simd_cpp_api/03_libraries/00_matrix/matmul_unaligned`）。
10. **官方样例的真实 shape（可做回归测试基线）**：`abs_gather_mask` 128×18（4 核，inputByteSize=2318）；`abs_duplicate` 64×11（4 核，elemLength=709）；`abs_unpad` 2048×14（8 核，28674/28672）；`abs_pad` 2048×7（8 核，14336）；`reduce_min` 16×4（4 核，76）。

---

## 3. 第 3 类：矩阵类 / 数值计算类算子在 Ascend C 上的公开实现经验 ★★

> **本轮最重要的发现就在这一节。**

### 3.1 `aclsolverCheevj`——官方任务书 + 完整算子设计文档（**和本队 eigh 几乎是同一道题**）

| # | 标题 | 链接 | 可信度 |
|---|---|---|---|
| 1 | **CANN/cann-ops-competitions `aclsolverCheevj` 算子设计文档**（含完整需求分析、原型定义、分核策略、Tiling 参数、性能目标表） | https://blog.csdn.net/gitblog_01058/article/details/157923791 | **官方内容**（转载自官方仓 `cann-ops-competitions`；页面自带"部分内容由 AI 辅助生成"声明 → **引用时应回追仓库原文**） |
| 2 | **CANN `aclsolverCheevj` 算子开发（任务书）** | https://blog.csdn.net/gitblog_01045/article/details/150784421 | **官方内容**（同上） |
| 3 | 官方仓（任务发布/作品提交） | https://gitcode.com/cann/cann-ops-competitions （`raw.gitcode.com/cann/cann-ops-competitions/raw/master/README.md` 可读；目录：`01_official/`、`02_enterprise/`、`03_university/`、`04_tasks/`、`05_honor/`、`submit_code/`、`tasklist/`） | **官方** |

**任务书要点**：

- 参考 **cuSOLVER 的 `cusolverDnCheevj`**，在昇腾 NPU 上用 Ascend C 实现**功能一致的 Hermitian 矩阵特征值分解算子**，走完设计 → 开发 → 测试全流程并提交至**昇腾算子开源仓**（`experimental` 目录）。
- 接口：`jobz`（'N' 仅特征值 / 'V' 特征值+特征向量）、`uplo`（'U'/'L'）、`n`、`a`（complex64 Hermitian，**任务书写列主序 Column-Major**）、`lda`、`w`（float32 特征值，**升序**）、`work`/`lwork`、`rwork`、`info`、`syevjInfo_t`（容忍度、最大扫描次数）。
- 功能硬要求：**必须实现泛化**，验收阶段用**泛化数据**验收；测试覆盖常规+边界场景；自验证报告完整可复现。
- **验收交付三类件**：fork 的个人代码仓（算子工程 + README + 多组 aclnn 调用测试）、自验证报告、**华为评审通过的算子设计文档**。验收以提交申请时代码为准，**72 小时内反馈**。
- 环境：**开源仓提供 100 小时免费时长**；建议用 **hidevlab notebook** 算力 https://hidevlab.huawei.com/online-develop-intro?from=hiascend

**设计文档要点（对 eigh 直接可复用）**：

- **算法**：**Jacobi 迭代法**，通过正交相似变换（**Givens 旋转**）逐步对角化；每次选 (p,q) 对，构造旋转矩阵 G 使 `A' = G^H A G` 的 `A'[p][q] = 0`。
  - 复数 Hermitian 旋转参数公式（原文）：`|A[p][q]| = sqrt(re²+im²)`；`phase = A[p][q]/|A[p][q]|`；`tau = (A[q][q]-A[p][p])/(2·|A[p][q]|)`；`t = sign(tau)/(|tau|+sqrt(1+tau²))`；`c = 1/sqrt(1+t²)`，`s = t·c`。
- **并行策略**：**并行 Jacobi 迭代（round-robin tournament）**，每 step 处理 **n/2 对**，均分到各核；n 为奇数时 **tournament pad 到偶数**。
- **算力分工：MIX AIC 1:2 模式** → **VEC 核做 Jacobi 旋转 + Q 累积，CUBE 核做 `V*Q` GEMM**。← 这是"**用 Cube 单元承担特征向量累积的矩阵乘**"的关键设计，正是把 eigh 从纯 Vector 变成 VEC+CUBE 协同的核心思路。
- **CUBE 核间并行**：GEMM 的 **M 维度分块**。
- **Tiling 参数（原文表格）**：`strideN = ceil(n, 128)`（**128 字节对齐**）；`srcN = lda`；`numBlocks = GetCoreNumAic()`（MIX 模式用全部 AIC 核）；`aN = ceil(n, 8)`（向量操作对齐）。
- **UB 使用**：**UB 192KB**；`TBufPool` 分配 **4 行 + 2 tmp = 6 个 aN × 4B**。
- **行主序适配难点（原文，极有参考价值）**：V 和 Q 在 Jacobi 迭代中涉及**列旋转**，直接跨步距（Strided）访存会降低 VEC 效率；解决办法是**加载 V/Q 的 p、q 列进 UB 时用 DataCopy 连续传输 + UB 内转置**，或**改用 CUBE 做行主序 GEMM 规避标量化访存**。
- **外部依赖**：`ops-solver/utils` 的 **`SplitRealImag`、`MergeRealImag`、`CMatmulCustom`**。
- **性能目标（0.8× GPU A100）**：

  | N | jobz | uplo | A100 耗时 | 目标上限 | A100 GFLOPS |
  |---|---|---|---|---|---|
  | 512 | V | U | 21.130 ms | **≤ 26.4 ms** | 16.9 |
  | 1024 | V | U | 87.717 ms | **≤ 109.6 ms** | 32.6 |
  | 2048 | V | L | 483.208 ms | **≤ 604.0 ms** | 47.4 |
  | 1024 | N | U | 8.293 ms | **≤ 10.4 ms** | 172.6 |
- **精度标准**：与 **Python `scipy.linalg.eigh`** 结果一致；满足 **AscendOpTest 工具默认阈值**。
- **内存需求**：约 `10 · n · strideN · 4` 字节 GM。
- **特性交叉覆盖表**（原文）：`jobz='N'` 跳过 V/Q/GEMM/MergeRealImag；`jobz='V'` 完整 VEC+CUBE；`uplo='U'/'L'` 走 `FillHermitian` 上/下三角分支；`n=1` 走 Host 快速路径；n 为奇数 tournament pad；`lda > n` 时 `SplitRealImag srcN=lda`；大矩阵走多核并行+CUBE。

> ⚠️ **重要提醒（避免误判）**：
> 1. 这是 **官方"社区任务"的任务书 + 设计文档**，不是**已完成的实现**。它给出的是"**怎么做**"的官方参考答案，而不是可抄的代码。
> 2. 本题是 **Hermitian（复数）**，本队 eigh 是 **实对称**。**实数版是复数版的特例**（虚部恒为 0）：Jacobi 公式、round-robin 配对、strideN 对齐、VEC+CUBE 分工、性能目标量级**全部可迁移**；但复数版需要 `SplitRealImag/MergeRealImag/CMatmulCustom`，实数版可以省掉，**实现复杂度反而更低**。
> 3. 任务书说"列主序"，设计文档说"统一行主序（Row-Major）以兼容 CANN 其他算子"——**两处口径不一致**，说明这块在官方内部也有调整。本队应以**自己的题面**为准，并优先选**行主序**（与 CANN 生态一致，能用 CUBE 做 GEMM）。
> 4. 该 CSDN 页面带 AI 生成声明，**在报告中引用其数字前，应回追 `gitcode.com/cann/cann-ops-competitions` 仓内原文**（本轮已确认仓库存在且目录结构一致，`04_tasks/01_community-task-2026/` 下有 `tasklist/`、`docs/`、`resources/`；`tasklist` 首项即为 `01d4a25d88fb40e2a79f60bcc9255042-aclblasCtrsmBatched-A2A3`，属同类 BLAS 社区任务）。

### 3.2 其它矩阵/数值计算类算子的公开实现经验

| # | 标题 | 链接 | 可信度 |
|---|---|---|---|
| 1 | **CANN ops-math `Slogdet` 算子深度解析：基于 AscendC 带部分主元 LU 分解的原生实现** | https://blog.csdn.net/未知分类/article/details/136755774 † | 社区（**LU 分解在 Ascend C 上的完整实现剖析**） |
| 2 | **CANN/ops-blas `rotg` 算子**（构造 **Givens 旋转**参数 a,b → r,z,c,s，**支撑 QR 分解**；含防溢出缩放；支持 Ascend 950 系列） | https://blog.csdn.net/gitblog_00228/article/details/154857937 | **官方内容**（官方仓镜像） |
| 3 | **ops-blas 核心解读：线性代数算子的 NPU 加速之路，从 GEMM 到矩阵分解**（GEMM、**LU/QR/Cholesky/SVD**、BLAS L1/L2/L3；1024×1024 GEMM 相对 scipy.linalg **32.9×**） | https://blog.csdn.net/2301_79516858/article/details/155522246 | 社区 |
| 4 | CANN **sip 信号处理加速库**深度解析（FFT radix-4、FIR、BLAS 小矩阵整体加载、**矩阵分解：SVD 分治算法、Cholesky 增量更新**、混合精度、多核并行；5–8× 加速） | https://blog.csdn.net/qq_17776737/article/details/157699943 | 社区 |
| 5 | **5 分钟快速上手：如何在昇腾 NPU 上使用 CANN ops-solver 进行矩阵计算**（矩阵分解/求逆/特征值求解；`cmatinv_batched`；**CANNLab 云环境 5 分钟**） | https://blog.csdn.net/gitblog_00068/article/details/157240854 | **官方内容**（官方仓镜像） |
| 6 | **CANN/asc-devkit 内置数据类型**（含 **complex32 / complex64** 及 fp4x2/fp8/half/bfloat16；位宽与特殊值编码） | https://blog.csdn.net/gitblog_00838/article/details/157046442 | **官方内容** |
| 7 | CATLASS 社区生态：如何参与昇腾算子模板库的贡献指南（StreamK 等） | https://blog.csdn.net/gitblog_00099/article/details/151539241 | 社区 |
| 8 | **CANN Ascend C 高阶 API（Libraries API）端到端样例指南：Matmul、激活函数与数学库直调实践**（12 类 80+ 可编译样例；Kernel 侧对象化五步法、Tiling 自动生成、多核切分、混合精度、**AIC/AIV 融合**） | https://blog.csdn.net/npu推理加速技术/article/details/156705255 † | 社区 |
| 9 | 昇腾 C **归约算子**样例指南 | https://blog.csdn.net/gitblog_00041/article/details/152392213 | 官方内容 |
| 10 | Ascend C **SIMD 转置 API**（NZ/ND 间 **16 种**排布变换；`TransDataTo5HD`、`DataCopy` 底层实现） | https://blog.csdn.net/gitblog_00986/article/details/151517888 | 官方内容 |
| 11 | CANN Ascend C `SetBType` 矩阵 API / 矩阵 B 参数配置 | https://blog.csdn.net/gitblog_00842/article/details/151947816 | 官方内容 |
| 12 | `asc_pair_reduce_sum` 向量归约求和（**输入输出地址需 32 字节对齐**，流水 `PIPE_V`） | https://blog.csdn.net/gitblog_00161/article/details/157118729 | 官方内容 |
| 13 | 超越 Pow - Ascend C 实现复杂算子（Reduce、MatMul）的策略（多级并行、分块计算、动态负载均衡） | https://blog.csdn.net/manong1ge/article/details/155469087 | 社区 |
| 14 | ops-math `Tile` 算子 Ascend C 实现详解：从 TBE 移植到多路径调度优化（维度合并、周期复用、5 种 TilingKey 调度、最高 **423%** 性能提升） | https://blog.csdn.net/硬件资源映射与调度优化技术/article/details/153227146 † | 社区 |
| 15 | CANN ops-math 原子级数学运算优化（INT8/INT4 低精度、**Exp/Log 在 FP16/INT8 下的误差控制与查表法**） | https://blog.csdn.net/2202_76097976/article/details/157840122 | 社区 |

**要点**：

- **Ascend C 原生支持 `complex32` / `complex64` 数据类型**（第 6 条），且 ops-solver 提供 `SplitRealImag` / `MergeRealImag` 等复数辅助工具——**复数路径是官方支持的一等公民**，这对 eigh 的泛化（如果题面含 Hermitian 变体）是利好。
- **LU / QR / Cholesky / SVD 在 CANN 生态都有对应实现或设计**（ops-blas 提供 LU/QR/Cholesky/SVD；ops-math 的 Slogdet 提供**带部分主元的 LU 原生实现**；sip 提供 SVD 分治与 Cholesky 增量更新）。→ **"矩阵分解在昇腾上不可实现"的判断是错误的；官方内部已有同类工程经验，只是没有公开源码。**
- **`rotg`（Givens 旋转）是 ops-blas 里的正式算子**——这正是 Jacobi 旋转的标量核心。→ **本队可在设计文档里引用 `rotg` 作为"Givens 旋转在 Ascend C 上有官方先例"的论据。**
- **CATLASS 不能用于 eigh**：上下两轮调研（本队 R1 的 CATLASS Symm/Trmm 观察 + 本轮官方文档核实）一致结论——CATLASS 定位是 **GEMM 及融合类**（样例为 Matmul/FA/Conv/MLA/GEMV），五层分层为 Device/Kernel/Block/Tile/Basic；官方文档**未涉及任何非 GEMM 数值分解算子的模板或扩展方式**。**只能借工程结构**（Tile 层"搬入—计算—搬出"、`TileCopy`/`ubStages=2` 双缓冲、`GemmIdentityBlockSwizzle` 分核排布、Device 层 `CanImplement/GetWorkspaceSize/Initialize/op` 调用范式）。
- **矩阵类算子的性能数字参考**：1024×1024 GEMM 相对 scipy.linalg **32.9×**（ops-blas）；`Transpose` 迭代达 **82% 峰值算力利用率**（个人博客，Vector 类算子的可达上限参考）。
- **eigh / 特征值 / 谱分解：中文社区公开的"完整可抄实现"仍为零**（与 R1 结论一致）。**但官方任务书 + 设计文档已经给出了算法选型（Jacobi）、并行策略（round-robin tournament）、算力分工（VEC+CUBE / MIX AIC 1:2）、Tiling 参数（strideN=ceil(n,128)）、性能目标（0.8× A100）与精度标准（对齐 scipy.linalg.eigh）**——这比 R1 的判断（"生态无现成可抄"）要乐观一档：**路线图是有的，代码没有**。

---

## 4. 第 4 类：CANN 9.0.0 安装、910B 使用与 CANNLab 云环境

### 4.1 CANN 9.0.0 关键事实（官方版本说明）

来源：https://www.hiascend.com/document/detail/zh/canncommercial/latest/releasenote/release-notes.md （**官方**）

- **配套 Ascend HDK**：25.7.RC1 / 26.0.RC1 / 25.5.X / 25.3.X / 25.2.X / 25.0.X。
- **三个组合包**：Toolkit、算子包（ops）、加速库（NNAL = atb + sip）。
  - Toolkit 内含：ascendnpu-ir 1.1.0、cann-asc-devkit、cann-asc-tools、cann-bisheng-compiler、**cann-simulator**、mindstudio-toolkit 26.0.0、pyACL 9.0.0 等。
  - ops 内含：cann-dvpp / opbase / ops-legacy，以及 **cann-hccl、cann-hixl、ops-cv、ops-math、ops-nn、ops-transformer（后 6 个支持独立升级）**。
- **ops 与 Toolkit 解耦**：ops 9.0.0 可配 toolkit 9.0.0 **或 8.5.2**（反之亦可）。
- **安装方式新增 apt / pip**（共 conda / yum / apt / pip 四种），一站式下载安装使部署时长 **2h → 45min**；"合一包"（驱动+Toolkit）支持 `--whitelist` 指定安装；支持 **numpy 2.x**。
- **子包独立升级**：`./cann-hixl_x.y.z_linux-aarch64.run --upgrade`，自定义路径加 `--install-path=/home/custom_path`。
- **新增硬件**：Ascend 950PR（Atlas 350 加速卡）。
- **OS 兼容性新增**（**关键**）：veLinux 2.0、Alinux 3（Atlas 350）、**Ubuntu 22.04.5（仅 Atlas 200T A2 Box16）**、UOS V25（6.6 内核）、AntOS（6.6 内核）、CTyunOS4-25.07。→ **Ubuntu 24.04 与 26.04 均未提及**；**910B / 910B4 字样在版本说明中未出现**（硬件以 Atlas A2/A3 系列、Atlas 350 等产品名表述）。
- **算子编程**：950PR 提供 200+ SIMD API、90+ Reg 编程接口、纯 C 接口、约 700 个 SIMT API；**融合编译与 `<<<>>>` 调用支持 CPU 模式与 SIM 仿真模式**。
- **已修复**（与本队相关）之一：**catlass 编译报错 `ld.lld: error: undefined symbol: CheckLogLevel`**；另一条 MatMul (32162,4096)@(32162,32768) 出 NAN。
- **已知问题仅 2 条**（int64 集合通信重执行、sendrecv 跨超卡死）——**均与算子开发/精度无关**，对本队是好消息。
- **废弃接口**：一批 aclnn 接口（GroupedMatmulV1~V4、FusedInferAttentionScore V1~V3 等）将于 **2027-03-30 之后版本删除**。
- **新增文档**：「220x 架构迁移到 351x 架构」兼容性迁移指南；编程指南新增 SIMT、SIMD+SIMT 混合编程章节。
- **性能工具**：文档中仅一句 **msprof 支持 `aicore-metrics` 选项采集自定义 PMU 指标**。

### 4.2 CANN 9.0.0 相关版本解读（社区，辅助理解配套关系）

| # | 标题 | 链接 | 可信度 |
|---|---|---|---|
| 1 | CANN 9.0.0-beta.1 版本说明全解读：**四层版本配套矩阵**、新增特性与子包独立升级实践 | https://blog.csdn.net/未知分类/article/details/152392152 † | 社区 |
| 2 | CANN 9.0.0-beta.2 发布说明详解：版本配套关系、Ascend 950PR 新特性与子包独立升级实战 | https://blog.csdn.net/未知分类/article/details/160557877 † | 社区 |
| 3 | CANN 9.0.1 版本发布解读：版本配套、接口废弃迁移与子包独立升级实操 | https://blog.csdn.net/未知分类/article/details/152637832 † | 社区 |
| 4 | CANN 9.1.0 Release Notes 深度解读：版本配套矩阵、算子库新特性与接口迁移指南 | https://blog.csdn.net/深度学习/article/details/154002588 † | 社区 |
| 5 | CANN PTO-ISA 打包与发布指南：`.run` 自解压安装包构建、**full/run/devel 三种安装类型**、静默/交互式安装、卸载升级 | https://blog.csdn.net/未知分类/article/details/161041838 † | 社区（**`.run` 安装参数细节**） |

**要点**：**"四层版本配套矩阵" = Ascend HDK / 组合包 / 可独立升级子包 / 开源子包**——安装前必须先把这四层对齐，否则会出现"能编译不能跑"或"算子找不到"。`.run` 包有 **full / run / devel** 三种安装类型（仅编译场景不必装全量）。

### 4.3 CANNLab 云环境与免费算力

| # | 标题 | 链接 | 可信度 |
|---|---|---|---|
| 1 | **如何零基础搭建昇腾 NPU 开发环境：CANNLab / Docker / 手动安装 3 种方式实战**（CANNLab 免设备 5 分钟上手；驱动/固件、Toolkit+Ops、torch_npu、环境变量、源码分支匹配、算子编译验证 3 条命令） | https://blog.csdn.net/gitblog_00174/article/details/156175508 | **官方内容**（官方仓镜像） |
| 2 | 如何快速搭建 ops-nn 开发环境：Docker、**CANNLab** 与本地部署 3 种方式完整实战（`-devel` 镜像、设备挂载、AddExample 验证） | https://blog.csdn.net/gitblog_00156/article/details/152104343 | 官方内容 |
| 3 | CANN/ge 快速安装指南：**CANNLab 云环境**、Docker 镜像部署及手动安装（区分"仅编译"与"需运行样例"两种适配配置） | https://blog.csdn.net/gitblog_00422/article/details/152705129 | 官方内容 |
| 4 | CANN PyPTO 环境部署与源码编译安装指南（编译态/运行态区分、CANNLab、Docker、手动源码） | https://blog.csdn.net/深度学习/article/details/153811650 † | 社区 |
| 5 | 使用**启智社区免费昇腾 910B** 部署 LLM（新建云脑调试任务、选显卡/镜像/模型） | https://blog.csdn.net/qq_44193969/article/details/144660483 | 个人（**免费 910B 的另一来源**） |
| 6 | **hidevlab notebook 算力（100 小时免费）** | https://hidevlab.huawei.com/online-develop-intro?from=hiascend | **官方**（CANN 社区任务书指定环境） |
| 7 | 昇腾 2025 开发者激励政策：如何免费获取 AI 算力补贴 | https://blog.csdn.net/proceseed/article/details/152901879 | 社区 |
| 8 | CANN 开发学习经验（cann-learning-hub：模型迁移/ATC/Ascend C 自定义算子/推理部署/调优，Jupyter Notebook + 远程 VSCode） | https://blog.csdn.net/2601_96708905/article/details/163475370 | 社区 |
| 9 | 昇腾社区**算子开发镜像**（公众号提及提供算子开发镜像） | 见 https://www.hiascend.com/developer/ （下载页） | **官方** |

**要点**：

- **三条环境路线（社区共识）**：**CANNLab 云环境**（免设备、5 分钟上手）> **Docker 镜像**（有设备时最快）> **手动安装 .run 包**（完全可控，适合本机/长期开发）。→ 本队应走"**本机手动安装（编译 + CPU 域调试）+ 云上 CANNLab/启智/hidevlab 跑性能**"的双轨。
- **CANNLab 入口**：https://gitcode.com/org/cann/cannlab （项目 README 已记录）；**hidevlab 100 小时免费**（官方任务书指定）。
- **启智社区**也提供免费 910B（云脑调试任务）——第三条免费算力来源（R1 已确认启智 910B 可用）。
- 官方仓镜像文档强调：搭环境时要**区分"仅编译"与"需运行样例"**两种配置——**对本队意味着："本机装到能编译 + 跑 CPU 域"即可，不必强求本机跑通真机样例**（真机交给云）。

---

## 5. 总结与对本队的建议

### 5.1 本轮调研改变了什么判断

| 判断项 | R1（GitHub/GitCode 生态） | R4（中文社区） | 净变化 |
|---|---|---|---|
| eigh 有无可抄实现 | 无 | **仍无完整实现**，但找到**官方任务书 + 完整设计文档**（aclsolverCheevj） | **↑ 显著**：路线图有了 |
| eigh 算法选型 | Jacobi（自研推断） | **官方任务书即选 Jacobi**，且给出 Givens 公式、round-robin 配对、n/2 对/step | **↑ 印证** |
| 算力分工 | 未定 | **官方设计：MIX AIC 1:2（VEC 做旋转+Q 累积，CUBE 做 V*Q GEMM）** | **↑ 新增关键设计** |
| Tiling 参数 | 无 | **strideN=ceil(n,128)、aN=ceil(n,8)、UB 192KB、TBufPool 4行+2tmp=6aN·4B** | **↑ 新增关键参数** |
| 性能目标 | 无 | **0.8× A100，N=512/1024/2048 四档具体毫秒上限** | **↑ 新增量化目标** |
| 精度标准 | 题面 | **对齐 scipy.linalg.eigh + AscendOpTest 默认阈值** | **↑ 印证** |
| Ubuntu 26.04 可行性 | 待验证 | **官方完全未支持**；但 **Ubuntu 24.04 有 CANN 9.0.0 跑通实证**；容器化是社区推荐降险路线 | **↓ 风险确认** |
| 无卡开发 | 可行（CPU 域 + 云） | **进一步细化**：CPU 域完整命令/白名单/gdb 多进程法；profiling 只能在真机 | **↑ 可执行性提升** |

### 5.2 给本队的 14 条具体建议

**A. 情报与合规（立刻）**

1. **回追 `gitcode.com/cann/cann-ops-competitions` 仓内 `aclsolverCheevj` 原文**（`04_tasks/01_community-task-2026/` 下 `docs/`、`tasklist/`）。本报告引用的设计文档来自 CSDN 镜像且带 AI 生成声明，**数字（strideN、UB 192KB、性能表）必须用仓库原文复核后才能写进自己的设计文档**。同样核对 `aclblasCtrsmBatched`（同批社区任务）的任务书格式——**"社区任务"的任务书结构，与本赛题面结构很可能同源**。
2. **把 `aclsolverCheevj` 设计文档当作"官方参考答案"来对齐自己的设计文档结构**（需求背景 → 需求分析 → 原型定义 → 详细设计（Host/Kernel/调用流）→ 支持硬件 → 约束限制 → 特性交叉分析 → 可维可测分析（精度/性能标准 + 兼容性））。这既提高评审友好度，也在合规上天然安全（全部数值步骤自研）。
3. **注意合规红线与本发现的边界**：`aclsolverCheevj` 是**官方社区任务**（"提交到昇腾算子开源仓"），而本队赛事**禁止调用 `/aclnn` 分解类接口、禁止 CPU 回退**。**照抄算法与设计思路是合规的（知识），照抄代码/调用官方 solver 接口是违规的**。建议在方案里显式声明"算法自研，仅参考公开设计思路"。
4. **人工补三条通道**（本轮无法覆盖，价值高）：① 知乎（登录后搜"昇腾 算子 / Ascend C / CANNJudge"）；② 微信内搜「昇腾AI行业创新大赛 电力行业算子专场」原文全文（含报名细则，确认 10 题题面与算力申请流程）；③ B 站 `CANN挑战赛赛题解析`（av117246399614675）官方赛题解读直播录像。

**B. 环境施工（Ubuntu 26.04 风险处置）**

5. **不要与 Ubuntu 26.04 硬碰**。推荐路线：**优先用 Docker 容器（Ubuntu 22.04/24.04 基础镜像）装 CANN 9.0.0**，宿主只负责挂载驱动设备；**同期并行准备"本机原生安装"作为备选**。社区实证：asc-tools Dev Container 在 Ubuntu 24.04 容器中搭 AscendC 环境（含"驱动只读挂载 + CANN 包容器内安装"的设计）已跑通。
6. **优先试 `apt` / `pip` 安装方式**（CANN 9.0.0 新增），依赖冲突会比 `.run` 包少；`.run` 包则先用 **`run` 或 `devel` 类型**（不必 full）。多版本共存用 `--install-path`。
7. **先锁四层配套矩阵**（Ascend HDK / 组合包 / 可独立升级子包 / 开源子包）再动手装。**安装前先确认 910B 对应的架构号（`dav-*`）**——官方 CPU 域调试文档只给了 `dav-2201` 示例值，需按实际芯片核对。
8. **安装坑预备清单**（直接照抄排查顺序）：`export USER=root`（root 安装）；`ld` 找不到 → 检查 `LD_LIBRARY_PATH`/环境变量；cmake 配置错误 → 比对官方样例的 `CMakeLists.txt`；CANN 路径错误 / 权限不足 / "算子找不到" → 检查 OP 库安装与注册；Python 导入失败 → 版本不匹配。

**C. eigh 技术执行（最重要）**

9. **首版算法路线确认：Jacobi 旋转 + round-robin tournament 并行**（官方任务书即此路线，且 R1 的独立判断也是 Jacobi——两条独立来源一致，**不要再花时间纠结三对角+QL**，把它留作性能二阶段）。
10. **Tiling 直接采用官方设计参数起步**：`strideN = ceil(n,128)`（128B 对齐）、`aN = ceil(n,8)`、`numBlocks = GetCoreNumAic()`、**UB 192KB 按 `TBufPool` 分 4 行 + 2 tmp = 6 个 aN×4B**。⚠️ 注意 R1 从 `Luan-Qi/CANN-operator-challenge-2026` 记录到 910B 的 **UB 是 256KB**，而本设计文档写 **192KB**——**两者冲突，必须回原始文档/实测确认真实可用 UB 容量**，这直接决定单次能驻留几行。
11. **认真设计"Q 累积"的分工**：官方思路是 **CUBE 核做 `V*Q` GEMM**，从而避开"列旋转跨步距访存"的低效。**对实对称版，这条路更简单**（无虚部，可用 `Matmul` 高层 API 直接做行主序 GEMM）。**建议首版就用"VEC 做旋转 + CUBE 做累积"的 MIX 模式**，而不是纯 Vector 硬扛——这是官方设计里最值钱的一条。
12. **把"访存"当第一优化目标**（两条独立来源印证："性能瓶颈在搬运不在计算"、"60% 以上性能问题源于内存子系统"）。具体动作：① 一次 `DataCopy` 搬入尽量多的行/列，做尽可能多的旋转（**提高计算访存比**）；② 用 **910B 可用的 `DataCopyPad`** 处理非 32B 对齐的行宽（`n` 非 32 倍数时必然遇到）；③ 双缓冲（TQue/`db`）重叠 DMA 与计算；④ 多核按 **n/2 旋转对**均分，注意 **n 为奇数时 pad 到偶数**。
13. **对齐硬约束清单（写进编码规范）**：`DataCopy` 长度与 UB 起始地址 **32B 对齐**；Vector 操作数起始地址 **32B 对齐**；UB 数据块 = 32B；`baseK` 按 C0_size 对齐（float=8、half=16）；ND+float 输出搬出偏移需 **512B 对齐**。**Tbuf 划分时先把大块、对齐要求高的排前面**（官方案例：先划 4B 导致后续 tensor 地址 = 164 非对齐 → AiCore Error）。

**D. 调试与验证（无卡主力路径）**

14. **把 CPU 域孪生调试做成"三件套脚本"**，并在 CH1/Day1 就跑通：
    - **编译**：`cmake -B build -DCMAKE_ASC_RUN_MODE=cpu -DCMAKE_ASC_ARCHITECTURES=dav-<实际架构号>`；源码加 `#ifdef ASCENDC_CPU_DEBUG` + `#include "cpu_debug_launch.h"`；输出 `*_cpu` 可执行文件。
    - **调试**：单核功能 bug 用 `set follow-fork-mode child`；**涉及核间同步（多核 Jacobi 必然涉及）必须用多进程模式** `set detach-on-fork off` → `catch fork` → `info inferiors` → `inferior N`。printf 用 `#ifdef __CCE_KT_TEST__` 隔离。
    - **内存/对齐扫描**：`mssanitizer`（编译**和链接**都加 `-g --cce-enable-sanitizer`）——它专门抓**非对齐访问**与**核内核间竞争**，正是 Jacobi 多核版的两大风险。
    - **清醒认识边界**：**CPU 域拿不到性能数据**（profiling 接口全部打桩、不能链接 `ascendcl`）。**性能调优必须上云 910B**。
15. **云算力三选一/并行铺开**：**hidevlab（100h 免费，官方任务书指定）** + **CANNLab（5 分钟上手）** + **启智社区免费 910B**。赛事邮件申请的算力到账后优先用于 **`msprof` 性能采集**（`aicore_time` / `aic_mte2_ratio` / `aic_mac_ratio`），按"先定瓶颈再动手"的顺序做单变量调优。
16. **精度自验用 `scipy.linalg.eigh` 作为 golden**（官方任务书即此标准），并在本机用 numpy/scipy 建立**泛化用例矩阵**（覆盖 n 的奇偶、n=1 边界、`n` 非 32B 对齐、不同 `n` 规模、`jobz='N'/'V'`、`uplo='U'/'L'` 若适用）。**泛化性是 0/1 门禁，优先于性能。**

### 5.3 一句话结论

> 中文社区里**没有 eigh 的可抄代码**，但**官方社区任务 `aclsolverCheevj` 的任务书 + 设计文档已经把"Jacobi + round-robin 并行 + VEC/CUBE 协同 + strideN 对齐 + 0.8× A100 目标 + scipy.eigh 精度标准"整套答案摊开了**——本队的 eigh 路线因此从"自研推断"升级为"**对齐官方设计后自研实现**"，最大的剩余风险不在算法，而在 **(a) Ubuntu 26.04 上把 CANN 9.0.0 装起来** 与 **(b) 多核 Jacobi 的访存效率**。

---

## 附录 A：本轮抓取的原始材料缓存

本报告的原始抓取结果与 21 篇官方文档正文（markdown）缓存在会话工作区内：

- `P0b-调研/_scratch/docs/` —— **21 篇昇腾社区官方文档正文**（markdown 镜像：CANN 9.0.0 版本说明、CPU 域孪生调试、非对齐四篇、Matmul 性能最佳实践、Matmul 精度问题案例、L2 Cache 切分、CATLASS、算子模板库、算子挑战赛 S1/S3/S4/S6/S7/S9 赛季页等），**约 264 KB**
- `P0b-调研/_scratch/` —— 各站点原始检索结果：`B_/C_/D_/E_/I_csdn_*.txt`（CSDN 五批共 90 组查询）、`F_juejin.txt`、`G_bili.txt`、`H_weixin.txt`（搜狗微信）、`hi_*.txt`（昇腾社区索引按主题切片）
- `P0b-调研/_scratch/fetch.py` `batch.py` `hifetch.py` `digest.py` —— 本轮自研的抓取/批次检索/索引抽取工具（仅用 Python 标准库，**未安装任何软件**），可直接复用于后续轮次调研

> 该目录为调研过程产物（现约 4.5 MB），可随时删除；报告正文已包含全部关键链接与结论。
>
> **原 `hiascend_llms.txt`（昇腾社区全站内容索引，12 MB）已删除以保持项目精简**，需要时一条命令即可重新拉取（这是本轮最有价值的检索入口，强烈建议后续调研复用）：
> ```bash
> curl -sSL https://www.hiascend.com/llms.txt -o hiascend_llms.txt
> # 索引中每条形如：- [标题](页面URL): 摘要 → [详情](llms-content/**.md)
> # 正文镜像 URL = https://www.hiascend.com/<详情中的相对路径>
> ```

## 附录 B：本报告的自评局限

1. **知乎完全缺失**（403），这是中文技术社区的重要板块，**本报告对知乎的覆盖为 0**。
2. **微信公众号仅到摘要级**，正文未读；公众号往往是赛事官方信息的第一发布渠道。
3. **B 站仅到标题级**，官方赛题解读直播未看。
4. `aclsolverCheevj` 设计文档来自 **CSDN 镜像 + AI 生成声明**，**其数字未经仓库原文复核**（已在 5.2 第 1 条列为立即行动项）。
5. 搜索引擎不可用导致**长尾内容可能遗漏**（例如某些只在知乎/个人博客、未被站内搜索良好索引的参赛复盘）。
6. 所有"性能数字/参数"均为**转载口径**，落地前应以官方文档/仓库原文为准。
7. **链接可用性**：昇腾社区 / 掘金 / GitCode / hidevlab 链接已逐一 HTTP 校验（200）；CSDN 中作者显示名含中文的链接（见第 0 节 `†` 说明）**未能稳定解析**，需按标题回搜。
