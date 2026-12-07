# 中文社区检索报告：CANN 算子竞赛 / eigh 题 / AscendC 优化 / 910B 实测画像

> 检索时间：2026-11-03（Asia/Shanghai）
> 检索范围：百度系（so360 代）、搜狗、Bing、Exa、GitHub、B 站、知乎（经 Exa 间接）、CSDN、博客园、华为云社区、昇腾社区、GitCode/AtomGit
> 平台口径：昇腾 910B / Atlas A2（dav-c220，`__NPU_ARCH__=2201`），20 AIC × 2 AIV = 40 AIV，fp32，CANN 9.0.0
> 可信度分级：🟢 官方文档/官方仓库 ｜ 🟡 第三方**有实测数据** ｜ 🔴 营销稿/AI 批量稿（不可用作依据）
> 铁律遵守情况：本文件是本次任务唯一写入的文件，未修改任何源码，未提交任何代码。

---

## §0 七行摘要

1. **找到了往届获奖方案，但不是线代题**：西工大官网有 S2 赛季金奖队的一手复盘（含"晚上 7 点还第一、7:40 被超"的现场细节），GitHub 上有西交大 S5 参赛队的**真实提交代码 + 技术复盘 README**（分支掩码、符号位技巧、多核跳跃分块）；但**全部是 ElementWise 类题，没有任何 eigh/矩阵分解题的获奖复盘**。
2. **eigh 题的公开进展 = 0**：中文社区、GitHub、知乎、B 站、CSDN、官方讨论区全部检索，**未检索到任何队伍公开 eigh 题的实现、分数细节或优化思路**；榜单只有分数，无过程。
3. **本次最大的意外收获**：另一个同用 CANN Judge 平台的赛事（中国电信星辰杯）有一支队伍把**平台机制 + 910B4 硬件实测**写成了公开文档仓库（2026-09），含 12 项带方法的实测数字（框架 scalar 地板 ~4 µs、单核 GM→UB 有效带宽 109 GB/s、DMA 启动固定开销 ~1.72 µs、满负荷升频到 ~1650 MHz、msprof 分项占比表），可信度高于任何中文博客。
4. **官方优化教程里唯一带硬数字的是 5 篇系列的第 03、05 篇**：TPipe 移出 kernel 类使 `aiv_scalar_time` 281→236 µs（−17%，占比 21%→17%）、GM 地址 512B 对齐（32B 对齐只有 512B 的 70%）、单次搬运 ≥16 KB 才吃满带宽、归约换 API 13.94→8.44 µs —— 这四条可以直接对号入座到我们的标量瓶颈与小块搬运。
5. **主频：1.5 GHz 站不住，按 1.7~1.8 GHz 估**。官方从不公布 AI Core 主频；实机 `npu-smi` 在 910B3 上读到 1800 MHz；第三方在 910B4 上从 1220 次调用时间序列反推出满负荷稳态 ~1650 MHz；"1.5 GHz"只出现在 SEO/营销稿且同批文章连 L2 大小都自相矛盾（16 MB vs 48 MB），无一手证据。
6. **公开的 SyncAll 单次时延：仍然没有**。官方文档只有语义、无数字；唯一沾数量级的是官方 A3 DeepEP 文章（84 µs 粗粒度算子里 flag 发送+校验最高占 37.5 µs、约 45%，换软同步后整体 +47%）；第三方实测"6 对 SetFlag/WaitFlag ≈ 0 µs"（被流水掩盖）。结论：**少量 flag 便宜，全核屏障极贵**，但具体 µs 数要自己打点。
7. **中文社区信息丰富度判断**：算子开发教程/竞赛氛围/工具用法 → **丰富**；ElementWise 类优化案例 → **够用**；**矩阵分解/线代类（eigh、QR、SVD、Cholesky）→ 几乎空白**，没有可抄的实现，只能靠 CATLASS 模板（有 SYRK）+ 自己写；反倒是**判题平台机制**（计分公式、计时口径、限流、best_time 可查）在中文圈被写得比官方文档还细。

---

## §1 赛事本身：公开信息、往届获奖复盘、判题机制

### 1.1 本届官方赛事页（🟢 官方，页面更新 2026-09-20）

- <https://cann-elec.gccorg.com/> — 《昇腾AI行业创新大赛——2026电力行业算子专场》
- 主办：国家人工智能应用中试基地（能源领域电力方向）、南方电网超高压输电公司、华为、全球计算联盟、杭州天宽科技；协办：魔乐社区、神州鲲泰。
- 关键规则（与本地 `W571y_CONTEST_INTEL.md` 一致，此处为原文出处）：
  - **晋级规则**：每题有效提交按性能耗时排名，**前三名进入决赛**（不是总分前三）；共 10 道赛题。
  - 预赛 2026-11-06 12:00 截止；线下决赛 **2026-11-15（周日）· 广州**，一天，当场颁奖。
  - 预赛单项奖：每题第 1/2/3 名 = 5000 / 3000 / 2000 元（共 30 个奖项）；决赛：1 名 20000、2 名 15000、3 名 10000。
  - 榜单按**队名 + 队长**统计；须用报名时同一 AtomGit 账号第三方登录 CANN Judge，否则分数不计入赛事成绩。
  - 算力：报名后邮件申请，**每队累计不超过 3 次**；决赛算力由组委会统一提供。
  - **获奖队伍必须开源代码 + 发布经验总结博文才能领奖金** ← 这条意味着**决赛后一定会有一批官方认可的复盘博文出现**，是后续跟踪的最佳抓手。
  - 评测入口：<https://cannjudge.cn/public/2026_electronic>；官方讨论区：<https://atomgit.com/cann/elec-ops-inspection/discussions>（⚠ 实测抓取该 discussions 页为**空壳**，无任何帖子 → 官方答疑没有沉淀在公开网页上，别指望在这里找 eigh 题的官方口径）。
  - 官方给出的算子参考库：`elec-ops-inspection`（巡检/CV）、`elec-ops-prediction`（负荷预测）、`elec-ops-simulation`（电网仿真求解 —— 与我们的线代题最相关，但**不含 eigh**）。

### 1.2 判题平台机制（🟡 第三方一手实测，细到 API 字段；价值极高）

- <https://github.com/SOLECA794/MhcHeadCollapse/blob/main/CANNJudge计时与得分规则.md>（2026-09-14，中国电信星辰杯 C 组参赛队，同一 CANN Judge 平台）
- <https://github.com/SOLECA794/MhcHeadCollapse/blob/main/FACTS.md>（同仓库，事实源，含每 case `best_time` 表与榜单快照）
- <https://github.com/SOLECA794/MhcHeadCollapse/blob/main/PITFALLS.md>（同仓库，踩坑清单，含 dav-c220 编译/环境坑）

可用结论（对我们直接有用）：

| 机制 | 内容 | 对我们的含义 |
|---|---|---|
| 计分公式 | 每点 `100/(1+log₁.₅(t/T))`，T = 该点历史最优 | 与本地已确认的口径一致；t/T=1.5 得分腰斩，t/T>2 后衰减变缓 → **先修最差的点、再抠最优点** |
| `best_time` 公开 | API 返回每个测试点 `best_time` 字段，**全榜一致**；`GET https://cannjudge.cn/api/submissions/{id}` 免登录 | 可以不提交就读到别人的单点最优 → 精确定位我们每个 shape 的真实 gap（比看总分有用得多） |
| 时间单位 | CLI 打印的 `ms` 是**硬编码字符串**，API 原始返回是裸数字，**实际单位 µs** | 别被 `4.48ms` 骗成毫秒级 |
| 计时口径 | 端到端单算子 API（aclopExecuteV2）调用的 launch 前后 ACL event；不是纯 kernel 时间 | 小 shape 下 launch 开销占比被放大 → 减少 host 侧工作也有收益 |
| 提交模式 | `ranking_submission_mode=latest`（后提交覆盖前次） | 别在截止前用未验证版本覆盖好成绩 |
| 限流 | 提交 429，需冷却 **70~80 s** | 提交前先本地/实机排掉 CE，CE 输出 time=0 无法归因 |
| 同分排序 | 同分按**提交时间早**的靠前 | 分数打平时，早交占优 |

> ⚠ 一处分歧提示：该文档称"精度门槛 fp16 rtol/atol 1e-3、fp32 1e-4"，且"全部测试点通过才计分"。我们的赛题实际精度门是 `|Δλ| ≤ 1e-4 + 1e-4|λ|` 与 `‖A·V − V·Λ‖_F ≤ 1e-4‖A‖_F`（见 `W571y_CONTEST_INTEL.md`），不同赛题门槛不同，**不要照搬**。

### 1.3 往届获奖方案与复盘（Q1 的核心）

**① 西工大官网 · S2 赛季决赛（🟢 高校官方新闻，2024-10-12）**
<https://jsj.nwpu.edu.cn/info/1598/23245.htm>
- 队伍 "wanna be free"（龚熙尧、尹新祥）获**算子性能挑战命题金奖 + 8 万元**；赛季 500 支队伍 761 人报名；预赛每题性能前 3 名获 2000–5000 元单项奖（**与本届单项奖结构完全一致**，说明赛制沿革稳定）。
- 决赛形态：单题限时、实时榜单。
- **可直接照抄的三条教训（原文意思）**：
  1. "我们**没有很好地做出流水、进行 tiling 的切分**" —— 获奖队自己承认流水/tiling 是短板，说明**在 ElementWise 题上靠"接口用对 + 早优化"就能拿金奖，流水不是必需**。
  2. "我们对接口的利用比较好，而且**一上来就进行了一些优化，没有先实现**（节省时间）" —— 直接冲着优化写，不做朴素版本。
  3. "晚上 7 点多我们还是第一，**7:40 第一名战队又提交了一次，超过了我们**" —— 榜单是动态的，**截止前必须留提交窗口**（与我们"每点前三晋级"的规则叠加后更致命：最后一小时被人反超 = 直接出局）。

**② 西交大 · S5 赛季参赛开源代码 + 技术复盘（🟡 真实竞赛提交 + 真实排名，Apache-2.0）**
- 仓库：<https://github.com/ShwStone/Ascend-S5>；README：<https://raw.githubusercontent.com/ShwStone/Ascend-S5/main/README.md>
- 队伍 "宇宙不怎么闪烁"（西安交通大学）提交 Copysign（**第 9 名**，曾两度榜首）与 BitwiseLeftshift（**第 16 名**）。这是目前能找到的**最接近"竞赛实战代码"的公开材料**。
- 技术复盘要点（对我们可直接借鉴）：
  1. **分支用 SIMD 掩码而非 if**：`CompareScalar` 生成 mask + `Select`（`SELMODE::VSEL_TENSOR_TENSOR_MODE`），把数据相关的分支变成无分支向量选择 —— 我们 eigh 里"最大非对角元定位 + 是否收敛"的判断同理可做。
  2. **用 `LocalTensor::ReinterpretCast<float16_t>` 做位级技巧**，省掉精度转换与额外空间；**符号位可用 `RightShift` 15/31 + 判等**得到。
  3. **多核分块要照顾 L2**：各核不是连续切分，而是"分走跳跃的 10 块，间距 19"，并给出不均分 tiling 的 `beginLength/lastLoopLength/totalLength` 代码片段 —— 这是"40 核怎么切"的**实战答案**，比任何教程具体。
  4. 明确判断："**向量算子一般是 memory-bound，前提是完全向量化（SIMD）**"。
- 竞赛主页（已下线/待启动，仅存档价值）：<https://www.hiascend.com/developer/contests/details/690885c8c3264eb4947b353e4c2ecb04>

**③ 华为官媒 · 2024 年度冠军赛（🔴 品牌稿，无技术细节）**
<https://www.huawei.com/cn/huaweitech/publication/202503/developers-technology-chasing-light>（2025-03）
- 只确认了"昇腾AI创新大赛-算子挑战赛 2024 年度冠军赛，西安交大 LPC9033 夺冠"这一事实，正文是人物故事，**无实现细节、无数字**，不要指望从中提取方案。

**④ B 站 · S1 赛季决赛现场（🔴 只有氛围）**
<https://www.bilibili.com/video/BV1hU411Z7v4/>（2024-05）— 现场花絮，能看赛制与评委问法，无技术内容。

**⑤ 同平台姊妹赛事（🟢 官方公告，选型参考）**
- 2026 年 CANN 挑战赛-统一报名入口：<https://gitcode.com/cann-competition/2026CANNOperatorChallenge>（CANN 开源社区主办，依托华为算法挑战赛，配套算子开发课程；11 stars / 36 commits，**无赛题题解**）。
- 中国电信星辰杯（同用 CANN Judge）：CSDN 官方号通稿 <https://blog.csdn.net/csdn_codechina/article/details/166343535>（2026）—— 只说明"奖金加码直达 70 万"，无技术内容。

**小结（Q1 结论）**：往届获奖方案的**技术细节公开得很少**，能拿到的只有 ElementWise 级经验（掩码代替分支、位级技巧、多核跳跃分块、早优化、留提交窗口）。**没有任何一届公开过矩阵分解类赛题的解**。

---

## §2 AscendC 高质量优化教程（只收录**带具体数字**或用官方口径的）

> 检索结论先说：中文圈 2025-12~2026-04 之间出现了一大批标题夸张的 CSDN "Ascend C 优化秘籍/交响乐/实战"文章（`weixin_*`、`2501_*` 账号批量产出），**普遍无实测、互相转抄、部分页面直接 521 无法访问**，一律归 🔴。真正带数字的只有官方 5 篇系列 + 官方 Matmul 最佳实践 + 一个第三方实测仓库。

### 2.1 官方《Ascend C 算子性能优化实用技巧》系列（🟢 华为云社区/昇腾社区，2024）

| 期 | 主题 | 链接 | 有无数字 |
|---|---|---|---|
| 01 | 流水优化 | <https://bbs.huaweicloud.com/blogs/433234> | 无数字，但**机制最全** |
| 02 | 内存优化 | <https://bbs.huaweicloud.com/blogs/433889>（昇腾社区转载：<https://www.hiascend.com/zh/developer/techArticles/20240823-1>） | 无 |
| 03 | 搬运优化 | <https://bbs.huaweicloud.com/blogs/434779> | **有（4 条）** |
| 04 | Tiling 优化 | <https://bbs.huaweicloud.com/blogs/435547> | 未逐条核对 |
| 05 | API 使用优化 | <https://bbs.huaweicloud.com/blogs/438903> | **有（3 条）** |

**第 03 篇（搬运优化）实测数字** —— 平台：Atlas A2 训练系列 / Atlas 800I A2：

- **单次搬运 ≥16 KB** 才能较好发挥带宽；数据块越小，有效带宽越低（原文以不同数据量的带宽曲线给出）。
- **GM 地址 512B 对齐**：同等数据量下，32B 对齐场景**只能达到 512B 对齐场景的 70%**（原文明确"仅针对 Atlas A2 训练系列/Atlas 800I A2 生效"）。→ 我们是同一 SKU，**这条直接适用**：把矩阵按 512B（fp32 = 128 元素）对齐/补零，比按 32B 对齐能多拿 ~40% 带宽。
- **用 `DataCopyParams` 的 `blockCount/blockLen/srcStride/dstStride` 一次搬完**，不要 for 循环逐行搬（示例：16 行 × 每行取 2 KB，循环版每次 2 KB，参数版一次 32 KB）。
- 搬运 API 尽量用带 stride 的接口 → 对 eigh 的"按行/按列取矩阵、取上三角"场景非常直接。

**第 05 篇（API 使用优化）实测数字** —— 我逐字核对了 HTML 原文：

- **把 `TPipe` 对象移出 kernel 类，改为在 kernel 入口创建、类内只存指针** → 触发编译器对类内 Scalar 的常量折叠/常量传播：**`aiv_scalar_time` 从平均 281 µs 降到 236 µs（下降 17%），`aiv_scalar_ratio` 从 21% 降到 17%**。原文结论："在 **scalar bound** 的场景下可以使用此优化措施。" ← **这就是我们 n=16 场景（29% 纯标量 QL）的官方对口答案，且带数字**。
- **`Matmul` 使能 `AtomicAdd`**：平均 cycle 数 154181 → 135054，**性能优化 12.4%**（示例为 Add/atomic 场景）。
- **合理使用归约指令**（`BlockReduceSum` 等）：循环 100 次的三种写法耗时 **反例1 13 µs / 反例2 13.94 µs / 正例 8.44 µs**（**−39%**）。→ 我们三对角化/Sturm 里的归约（求 ‖·‖、点积）应换成块归约 API，而不是标量循环累加。
- 另两条（`TQueBind` 复用 VECIN/VECOUT 省 UB、`SetMaskCount` Counter 模式简化 mask 逻辑）无数字，但对 UB 吃紧的 n=256 有空间价值。

**第 01 篇（流水优化）**：给出双缓冲的标准写法 —— `TQue<VecIn, 1> queIn; pipe.InitBuffer(queIn, 2, 1024)`（第 2 个参数 = buffer 数 = 双缓冲），CopyIn/Compute/CopyOut 三段拆分重叠，`Iterate<false>` 走异步接口避免 AIC/AIV 同步依赖。**无数字**，是机制性指导。

### 2.2 官方《基于 Ascend C 的 Matmul 算子性能优化最佳实践》（🟢 官方，2024-10）——"怎么用满 40 核"的官方口径

- 原文：华为云社区 <https://bbs.huaweicloud.com/blogs/433080>；博客园全文镜像（可读性更好）：<https://www.cnblogs.com/huaweiyun/p/18469484>
- 平台：Atlas A2 训练系列 / Atlas 800I A2；shape M=4096, N=5120, K=4096。
- **实测数字（三段优化叠加）**：执行时间 **12045 µs → 2532 µs**；MTE2 **2452 µs → 808 µs**；等效带宽 **2491 GB/s → 3406 GB/s**。
- **本文最有价值的一句规格**："在当前案例使用的 AI 处理器上共 **20 个核，每个核中包含 1 个 Cube Core 和 2 个 Vector Core**"，并且 Matmul 由 Vector 侧发起、按 1:2 配比**切 40 个核** —— **这是"40 AIV = 20 AIC × 2"的官方一手佐证**（我们此前的推断在此被官方文档坐实）。
- 方法论可直接借：先用 Profiling 看 `aic_mte2_ratio`（示例 0.973 = MTE2 主导）与 `BlockDim`（示例 4，远小于 20 核）**判定瓶颈再动手**；"开启全部核并行"的预估收益 ≈ `MaxCore/CurrentCore`（示例 20/4 = 5 倍，实测 4.8 倍，**估算误差很小**）。→ 我们若发现有 shape 只用了部分 AIV 核，可直接按这个比例估收益。

### 2.3 第三方实测仓库（🟡 有方法、有数字，2026-09）

`MhcHeadCollapse` 仓库的硬件文档 <https://github.com/SOLECA794/MhcHeadCollapse/blob/main/Ascend910B硬件性能模型与延迟参考.md>（910B4 实机，CANN 8.5.0）：

| 结论 | 数字 | 方法 |
|---|---|---|
| **框架 scalar 地板** | **~3.9~4.0 µs** | 掏空全部自有标量代码后读 msprof `aiv_scalar_time`（两条不同路径一致，与 shape 无关） |
| **频率热身** | 前 ~25 次调用慢 2~3 倍（14 → 4.4 µs），**800 → 1650 MHz 升频** | 1220 次调用的时间序列 |
| **DMA 启动固定开销** | **~1.72 µs**（288 B 数据） | Case1 mte2 分项；288 B/1.72 µs = 0.17 GB/s，纯启动延迟 |
| **单核 GM→UB 有效带宽** | **109 GB/s** | 384 KB / 3.611 µs |
| 小数据量（≤384 KB） | mte2 时间几乎与数据量无关（2.7~3.6 µs） | 启动开销主导，带宽远未饱和 |
| **同步 flag 对（6 对）** | **≈ 0 µs** | 探针差分（与"同步有固定开销"的社区认知相反，小数量被流水掩盖） |
| Task Duration 抖动 | 同一二进制 ±2 µs 双峰（**"标称值"是双峰交替**） | msprof 连续采样下，对比实验必须多采样取稳定值 |
| host 侧 launch+sync | 12.2~16.3 µs（**单核 CPU** 环境） | 只说明共享/低配环境会拖累端到端 |

**对我们最值钱的推论**：① 如果我们的 n=15/16 已经接近 ~50 µs，那 **4 µs 的地板不是主因，29% 的 scalar 才是**；② **减少 DMA 启动次数（合并搬运）比提高带宽利用率重要**，因为 ≤384 KB 时时间与数据量无关；③ 评测前必须让芯片**热身到稳态**，否则单次测量可能落在升频过程中（这会解释一部分提交分数抖动）。

### 2.4 msprof 与工具链（🟡 用法类，非教程）

- 上述仓库的 `.rivet/scratch/msprof-case*/` 目录存了完整 msprof 产物路径与用法痕迹（`aiv_scalar_time/ratio`、`aic_mte2_ratio`、`icache_miss`），可作为"该看哪些指标"的参照。
- 官方"一小时玩转昇腾硬件算子调优工具"（B 站，见 2.5）覆盖同类内容。

### 2.5 视频（🔴/🟡 无字幕、无法引用数字，但有结构价值）

- 昇腾 CANN 官方 B 站号（mid=1190614918）：`BV1m8kcY8Evj`《【2024CANN训练营第二季】Ascend C 算子性能优化秘籍大放送》，2024-12-18，**7828 s ≈ 2 h10 min**，描述"介绍 Ascend C 算子如何进行性能分析及常用优化方法"；同合集（season 3922708，15 集）含《一小时玩转昇腾硬件算子调优工具》`BV1stBSYHERr`、《Ascend C 矩阵算子开发秘籍》`BV1wvmXY2Eyw`。**无字幕（`subtitle.list` 为空），无法引用数字**。
- UP 起飞的老谭（mid=668461244）：`BV1Kr2nYbE5y`《Ascend C 系列教程（高级）——性能优化（理论）》，2024-10-08，1723 s，明确覆盖"数据搬运优化、内存优化、API 使用层面优化"。**个人向、无字幕**。

### 2.6 教材（🟢 可信但入门）

- 上海交大 HPC 入门指南：<https://xflops.sjtu.edu.cn/hpc-start-guide/ascend/ascend-c/>（2026-08-29）
- 价值在于 **CUDA ↔ AscendC 概念对照表**（如 `__syncthreads()` ↔ `TQue`/`SetFlag/WaitFlag`、GM→L1→L0/UB 层次），适合快速给不熟悉 Ascend 的人建立模型。**全文无任何性能数字/主频**。

---

## §3 昇腾上的线性代数算子公开实现（Q3）

### 3.1 直接结论

**未检索到任何公开的 AscendC `eigh` / Cholesky / QR / SVD / 三对角化实现。** 检索了 so360、GitHub（`platform_search`）、B 站、知乎（经 Exa）、CSDN、GitCode/AtomGit，关键词覆盖 `AscendC Cholesky`、`AscendC QR 分解`、`昇腾 SVD 算子`、`对称矩阵 特征值分解 算子 昇腾`、`eigh 算子` 等，**全部无可用的实现代码或题解**。这不是检索不力，而是这个方向的公开沉淀确实为零（也意味着这就是本届 eigh 题的护城河）。

### 3.2 最接近的公开资产：CATLASS（🟢 官方算子模板库）

- 仓库：<https://gitcode.com/cann/catlass>（CANN 官方，v2.2.0，2026/10）
- 全称："Compute Architecture for Tensor Linear Algebra Subroutines on Ascend" —— 定位就是**昇腾上的线性代数子程序模板库**。
- 对我们有用的部分：
  - `examples/82_ascend950_basic_syrk` —— **SYRK（对称秩-k 更新 `C ← α·A·Aᵀ + β·C`）**。这是对称线性代数最核心的原语之一：我们的 Householder 三对角化、D&C 的秩-1/秩-2 修正（`A ← A − τ·v·vᵀ`）、以及对称矩阵乘，本质上都是 SYRK 形态。**注意该 example 标称 ascend950，移植到 A2 需要改 tiling/依赖**（`cann-910b-ops` / `cann-a3-ops` / `cann-950-ops` 是分开的依赖）。
  - `examples/78_x_attention` —— 明确面向 **Atlas A2**，可作为"在 A2 上跑 CATLASS 模板"的参考入口。
  - 其他：batched matmul、StreamK、multi-core splitk —— 对应我们的批量小矩阵（n=15/16/50/64 带 batch）场景。
  - CATLASS Python（`tla` DSL、MLIR、AutoSync，编译时间 −80%+）与文档站 <https://catlass.readthedocs.io/zh-cn/latest/>。
- 官方合作方提及：华南理工陆璐团队、科大讯飞、中国海洋大学王胜科团队。

### 3.3 其他相关

- 官方参考实现 `cheevj`（ops-solver）—— 我们本地已有镜像 `D:\cann2026\CANNJudge-总库\01-核心资产\官方参考\cheevj\`，是**唯一可对照的 eigh 级参考**，但它不是"公开社区实现"，且是我们要超越的对象。
- `elec-ops-simulation`（<https://gitcode.com/cann/elec-ops-simulation>）—— 赛事官方点名的"仿真求解"算子库，场景相关（节点电压/相角/潮流），但**不含特征值分解**。
- 通用数学库层面：LAPACK `syevd`、Eigen、MAGMA 的移植在中文圈**未见昇腾版本**；有 `tilelang 昇腾` 类 CSDN 文章（🔴 无实测、标题党），不采信。

---

## §4 真实 910B 性能画像：主频、吞吐、L2、带宽（Q4）

### 4.1 AIV 主频：1800 还是 1500？（**核心争议，结论：按 1.7~1.8 GHz 估**）

证据链（按可信度排序）：

| 证据 | 数值 | 来源/类型 | 可信度 |
|---|---|---|---|
| 实机 `npu-smi info -t common` | `Aicore Count=20`，`Aicore Freq(MHZ)=1800`，`curFreq=1800` | 第三方实机输出截图/记录（910B3），前序已归档于 `W571x_CLOCK_177.md` | 🟡 |
| 官方 msopprof 示例反算 | **1800.0 MHz** | 官方示例 + 吞吐反算（前序归档） | 🟡 |
| 时间序列反推升频 | 满负荷稳态 **~1650 MHz**（800 → 1650 升频） | 第三方 910B4 实机 1220 次调用序列（2026-09） | 🟡 |
| FP16 算力反算 | 280 TFLOPS / (20 核 × 8192 FLOP/cycle) = **1.709 GHz**；若 300 TFLOPS → 1.83 GHz | 第三方规格（mengyx.com.cn 2026-09） + 官方"20 核"口径 | 🟡 |
| "910B4 = 1.5 GHz" | 1.5 GHz | 仅见于 SEO/参数聚合稿（ai.so.com、word.baidu 文档、今日头条、中关村在线类） | 🔴 |
| 官方 AI Core 主频 | **从不公布**（官方只提供 50 MHz 的 `GetSystemCycle` 计时器） | 官方文档核查（前序 `W571x_CLOCK_177.md`） | 🟢（缺口本身） |

**判断**：① 三条互相独立的一手/半一手证据都指向 **1.65~1.8 GHz**；② "1.5 GHz"没有任何一手 `npu-smi` 或官方规格支撑，且**同批营销文章对 L2 大小都给出 16 MB / 48 MB 两种矛盾说法**（见 4.3），整体不可信；③ 因此**做理论下限估算时按 1.7~1.8 GHz，不要按 1.5**；④ 最稳妥的做法是在我们的比赛机上直接跑一次只读命令确认（`npu-smi info -t common`），一秒钟解决争议。

### 4.2 单核算力与数据通路（🟢 官方规格，第三方整理成表）

来源：<https://github.com/SOLECA794/MhcHeadCollapse/blob/main/Ascend910B硬件性能模型与延迟参考.md>（其标注 🟢官方 的条目来自 NPU 架构规格 3510 = 910B 系列）：

| 项 | 官方规格 | 按 1.8 GHz 折算 |
|---|---|---|
| Vector 吞吐 | **256 B/cycle**（数据来自 SIMD 寄存器堆，不是直接读 UB） | 460.8 GB/s（单 AIV 核） |
| L1 → UB（MTE1） | **128 B/cycle** | 230.4 GB/s |
| UB → L1（MTE3） | 128 B/cycle | 230.4 GB/s |
| L1 → L0A / L0B | 256 B/cycle | 460.8 GB/s |
| L0C → UB / L1（FIX） | 128 B/cycle | 230.4 GB/s |
| UB 容量 | 256 KB（默认约 248 KB 可用），32 B 对齐 | — |
| 矢量寄存器 | 256 B × 32；掩码 32 B × 8；地址 4 B × 8 | — |
| **指令队列深度** | **Vector 32 / MTE2 16 / MTE3 16** | ← **ILP 上限** |
| UB bank 结构 | 多 bank group，每组 2 读口 + 2 写口；最多"2 读 0 写"或"1 读 1 写" | — |
| GM ↔ UB 单核带宽 | **官方无数字**，第三方实测 **109 GB/s**（见 2.3） | — |

**对 eigh 的直接含义**：
- **指令队列深度 Vector=32** 是"能不能靠 ILP 掩盖延迟"的硬上限：循环体里独立的向量语句若不足 32 条，发射密度上不去；一旦有长依赖链（如 QL 迭代的 λ 更新），就只能靠**多 batch/多列并行**来填充，而不是靠单链展开。
- **Vector 读的是寄存器不是 UB**：所以"UB 访问延迟高"不能解释一切，**真正的成本常在标量访存（`GetValue`/`SetValue`）与依赖链**。
- UB bank 冲突：连续访问天然跨 bank；跨步访问才冲突。我们当前 kernel 里没有 `BlkStride/RepeatParams`（见 `W571x_CLOCK_177.md`），**所以 bank 冲突不是当前瓶颈，别在这上面花时间**。规避手段是访问连续 + 读写同一块时插 `SetFlag/WaitFlag`。
- **UB 可用量可以再挤出 8 KB**：编译选项 `--cce-disable-vf-stack-reserved-ubuf`（释放 6 KB SIMD VF 栈）+ `--cce-disable-asc-reserved-ubuf`（释放 2 KB 系统预留，代价是部分 Ascend C API 不可用）。我们实测环境 UB = 188416 B，n=256 时 UB 紧张，这条值得试（但要先确认没有用到被禁的 API）。

### 4.3 L2 大小

**未检索到可信数字。** 官方未公开；第三方规格表互相矛盾（同一批 SEO 文章分别写 16 MB L2、48 MB "智能 L2"），🔴 不予采信。唯一可用的间接线索来自 S5 参赛队的实践（§1.3 ②）：**分块时按"跳跃块、错开间距"的方式切分能给各核拿到不同的 L2 行**，说明 L2 复用确实是有效优化维度，但具体容量查不到。

### 4.4 单条向量语句吞吐（🟡 前序已归档）

前序 `LIT_ASCEND_PERF.md` §4 已给出"单条向量语句吞吐 + 1800.0 MHz 反算"；与本节 4.2 的官方 256 B/cycle 一致，**未发现冲突**。本次新增的是"指令队列深度 32/16/16"这一 ILP 硬约束，可作为对前序结论的补充。

---

## §5 跨核同步实测时延（Q5）

### 5.1 官方文档：只有语义，没有数字（🟢 但无用）

- CANN 9.0 `SyncAll`（核间同步）：<https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/900beta1/API/ascendcopapi/atlasascendc_api_07_0204.html>
- CANN 8.2.RC1 / 8.5 / 8.0 各版本同页：`atlasascendc_api_07_0204.html`（8.x）与 `..._07_0197.html`（8.0.RC3.alpha003）内容等价。
- 官方只给**用法与约束**（例如"指定逻辑 numBlocks 不得大于实际核数，否则框架多轮调度会插入异常同步，导致 Kernel 卡死"），**没有任何时延/开销数字**。
- 开源侧文档同源：<https://gitcode.com/cann/asc-devkit/blob/master/docs/zh/api/SIMD-API/basic_api/sync_control/inter_core_sync/SyncAll.md>

### 5.2 唯一沾数量级的材料：官方 A3 DeepEP 细粒度并行实践（🟡 官方技术文，经第三方镜像）

- 镜像全文：<https://www.yeyulingfeng.com/564684.html>（2026-04-29，原文为昇腾官方技术文章"昇腾以 AICore 为中心的 DeepEP 细粒度并行实践：基于超节点的细粒度乱序优化"，Atlas A3 SuperPoD / 800 A3，48 AIV）
- **数字**：
  - 粗粒度基线算子总耗时 **84 µs**，其中 AICore 实际数据传输仅 **17 µs（20%）**；
  - **Flag 发送与校验耗时最高达 37.5 µs**；`cumSum` 地址计算约 15 µs；
  - 改为"**以数据为信号**"的 AICore 级软同步（替代阻塞式 `SyncAll` 全核同步）后，**较粗粒度基线提升 47%**；
  - 打点手段：`GetSysTimeCycle` / `PinBarrier`。
- **可用结论**：在小算子里，**核间同步/flag 校验是主要成本项**（45% 量级），"少同步、用数据本身当信号"是官方自己验证过的方向。这与我们已知的"全核头开销 20~21 µs（整 kernel 一次性）"方向一致。

### 5.3 第三方实测：少量 flag 很便宜（🟡 有探针差分）

- `MhcHeadCollapse` 硬件文档实测表：**"同步 flag 对（6 对）≈ 0 µs"**，方法为探针差分；文档同时记录 **v018 版本"weight/x 批量 DMA 到 UB（但固定同步成本大于收益，被证伪）"**。
- 判读：**SetFlag/WaitFlag 在个位数对时基本免费（被流水掩盖）**，真正贵的是**全核屏障（SyncAll）**与**大数量级 flag 轮询**。→ 我们若把全核同步替换为"按需的 `CrossCoreSetFlag`/数据就绪标志"，理论上能把 20~21 µs 的全核开销削掉，但收益上限也就这个量级（相对 n=200/256 的 12 ms/193 ms 可忽略，**对 n=15/16 的 ~50 µs 才是真金**）。

### 5.4 未检索到的部分

- **没有任何公开的"单次 `SyncAll` 在 910B/40 AIV 上的 µs 或 ns 数值"**：官方文档、官方仓库、知乎、CSDN、GitHub issue 全部没有。搜索结果顶到前面的永远是同一份官方文档的多个版本镜像。
- 相关但无数字的：CSDN《…核异常与同步机制失效的深度排查》（<https://blog.csdn.net/weixin_27442001/article/details/159974663>，2026-04）——讲的是 `halCqReportRecv failed`、`SyncTask: No logic report` 这类**故障排查**，不是性能数字，且为 AI 批量稿风格，🔴 仅作线索。

---

## §6 可直接拿来用的东西（链接 + 一句话价值）

| # | 链接 | 一句话价值 |
|---|---|---|
| 1 | <https://github.com/SOLECA794/MhcHeadCollapse/blob/main/Ascend910B硬件性能模型与延迟参考.md> | 910B4 上唯一一份"带方法+数字"的硬件基线（4 µs scalar 地板 / 1.72 µs DMA 启动 / 109 GB/s 单核带宽 / 32-16-16 指令队列深度 / UB 256 KB 释放办法） |
| 2 | <https://github.com/SOLECA794/MhcHeadCollapse/blob/main/CANNJudge计时与得分规则.md> | 判题平台口径全解：单位是 µs、`best_time` 可免登录查、提交 429 冷却 70~80 s、同分看提交时间 |
| 3 | <https://github.com/ShwStone/Ascend-S5>（README）：<https://raw.githubusercontent.com/ShwStone/Ascend-S5/main/README.md> | 唯一公开的真实竞赛提交代码 + 复盘：`CompareScalar`+`Select` 无分支化、`ReinterpretCast` 位级技巧、多核跳跃分块省 L2 |
| 4 | <https://bbs.huaweicloud.com/blogs/438903> | 官方：TPipe 移出类 → scalar 281→236 µs（−17%）；归约换 API 13.94→8.44 µs（−39%）；AtomicAdd 12.4% |
| 5 | <https://bbs.huaweicloud.com/blogs/434779> | 官方：512B 对齐 = 32B 对齐的 1.43 倍带宽（A2 专属）；单次搬运 ≥16 KB；用 stride 参数替 for 循环 |
| 6 | <https://www.cnblogs.com/huaweiyun/p/18469484> | 官方 Matmul 最佳实践：4→20 核 12045→2532 µs；并**官方坐实"20 核 ×(1 Cube+2 Vector)"** |
| 7 | <https://www.yeyulingfeng.com/564684.html> | 官方 A3 实践：flag 发送/校验占 84 µs 中的 37.5 µs，改软同步 +47% —— 同步贵的最硬证据 |
| 8 | <https://jsj.nwpu.edu.cn/info/1598/23245.htm> | 往届金奖队复盘原话："没做好流水/tiling"、"一上来就优化"、"7:40 被反超" |
| 9 | <https://cann-elec.gccorg.com/> | 本届唯一权威规则页：每题前三进决赛、决赛 11-15 广州、获奖须开源+博文 |
| 10 | <https://gitcode.com/cann/catlass> | 官方线代模板库，`82_...syrk` 是最接近我们需求的对称原语（注意 ascend950 需移植） |
| 11 | <https://www.bilibili.com/video/BV1m8kcY8Evj> | 2 h10 min 官方性能优化全程课（无字幕，只能看），配套 `BV1stBSYHERr` 调优工具 |
| 12 | <https://xflops.sjtu.edu.cn/hpc-start-guide/ascend/ascend-c/> | CUDA↔AscendC 概念对照，给新人 30 分钟建立心智模型 |

---

## §7 查不到的清单（明确"未检索到"，不编造）

1. **eigh / 对称特征值分解题的公开实现**：未检索到（中文社区、GitHub、GitCode/AtomGit、知乎、B 站、CSDN 全覆盖）。包括任何语言的昇腾版 `syevd` 移植。
2. **任何一届算子类竞赛关于矩阵分解题的获奖复盘、PPT、视频**：未检索到。往届可得的复盘全部是 ElementWise 类（Copysign / BitwiseLeftshift / 各种融合算子）。
3. **本届 eigh 题的官方答疑记录、直播回顾文字稿**：未检索到。官方讨论区页面（atomgit discussions）抓取为空壳；赛事群为微信群（非公开）。
4. **单次 `SyncAll`（40 AIV）的 µs/ns 实测数字**：未检索到。只有"整 kernel 全核头开销 20~21 µs"与"A3 上 flag 校验 37.5 µs"两个间接量级。
5. **910B AI Core 官方标称主频**：官方从未公布（属于公开缺口，不是检索失败）。"910B4 = 1.5 GHz"的一手来源：未检索到，只有营销稿。
6. **910B/910B4 的 L2 容量官方值**：未检索到可信数字（营销稿给出 16 MB 与 48 MB 两种互相矛盾的说法）。
7. **AscendC `Cholesky` / `QR` / `SVD` 的公开实现或官方模板**：未检索到。CATLASS 里最接近的只有 SYRK。
8. **40 AIV 满核利用的"带具体数字"的第三方教程**：未检索到。带数字的只有官方 Matmul 最佳实践（Cube 侧 20 核），AIV 侧的核数/负载均衡没有公开定量材料。
9. **msprof 里"标量指令单条成本（cycles）"的官方数值**：未检索到（官方只说"极低"，无特性表）。
10. **本届/往届的决赛现场赛制细则（限时多久、是否闭卷、机器规格）**：未检索到文字版，只有"一天、广州、统一提供算力"。
