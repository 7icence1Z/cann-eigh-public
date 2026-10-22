# REPORT-M5 · 模式三循环加强接线（四型记忆 + ruflo 可重建索引）

> 子代理 T3 交付报告｜日期 2026-10-16｜依据《工程设计草案 v0.1》§4/§5/§6 与《交接文档》
> 沙盒根：`/mnt/c/Users/汪子恒/Desktop/cannjudge-subagents/t3`
> 只读参考：`/home/wzh/go/cannjudge/eigh/`（ledger.md / dashboard / docs）、`/home/wzh/go/ruflo-runtime/ruflo-mcp-lite.py`

---

## 0. 结论速览

| 交付物 | 状态 | 说明 |
|---|---|---|
| `memory/facts.md`（F 事实） | ✅ | 9 组 83 条基线事实（avg=0.6566、kernel md5 `6c4ccf36…`、形状表、910B3 20AIC+40AIV、`EIGH_UB_USABLE=188416`、判分口径 `rtol=atol=5e-3`） |
| `memory/conclusions.md`（C 结论） | ✅ | 21 条：8 条已证实 `[VALID]` + 10 条 `❌[INVALIDATED]`（含证据链）+ 3 条未解；D 区保留推翻追加说明 |
| `memory/process.jsonl`（P 过程） | ✅ | 29 条（从 ledger.md R11–R38 提取：round/label/ts/family/direction/verdict/avg） |
| `memory/semantics.jsonl`（S 语义） | ✅ | 14 条（M1 GM 后端假设、M2 按 batch 切片 workspace + tA/tQ 迁出 UB、Gemini 三条路线、失败模式、未解问题） |
| `memory_hub.py` | ✅ | `MEMORY_DIR` 可配、`RufloLiteBridge`、`rebuild_index`、`ingest_round`、`retrieve_context`、`redact_for_gemini`；CLI `status/rebuild/query/test-redact/test-agent` |
| `.index_cache.json` | ✅ | 本机索引缓存（113 docs + BM25 统计 + 向量） |
| 实测运行 | ✅ | rebuild / query / test-redact / status / test-agent 全部 EXIT=0（下方 §6 完整输出） |

**关键决策落实（草案 §4.3 选项 B、§5.3 建议）**：
- **scheduler 继续管机械推进**；ruflo 只管 `memory_* / embeddings_* / agent_*` 三族（M5 只接这三族，未引 `workflow_* / task_*` 以免与 `tasks.db` 出现双重状态源）。
- **本机 md+jsonl 为唯一真相源，ruflo 只做可重建索引**（`ruflo 挂掉不丢知识`）。
- 失效策略 = **标记 `[INVALIDATED]` + 追加推翻说明**，不物理删除。

---

## 1. 交付物清单

```
/mnt/c/Users/汪子恒/Desktop/cannjudge-subagents/t3/
├── memory/
│   ├── facts.md            7120 B  （F 事实，本机真相源）
│   ├── conclusions.md      7538 B  （C 结论，VALID/INVALIDATED + 证据链）
│   ├── process.jsonl       9839 B  （P 过程，29 行）
│   └── semantics.jsonl     8904 B  （S 语义，14 行）
├── memory_hub.py          34307 B  （中枢：桥接/索引/检索/脱敏/CLI）
├── gen_process.py                   （ledger.md → process.jsonl 抽取器）
├── gen_semantics.py                 （S 语义生成器）
├── .index_cache.json            449 KB （本机索引缓存：docs + BM25 + 向量）
├── REPORT-M5.md                     （本报告）
└── .claude-flow/  .swarm/  ruvector.db   （ruflo 侧可重建索引产物，均在沙箱内）
```

---

## 2. 四型记忆设计落地（对照草案 §5.2）

| 型 | 内容 | 载体（本机真相源） | 检索方式 | 生命周期 |
|---|---|---|---|---|
| **F 事实** | 坐标/常量/hash/ID | `memory/facts.md` | 精确 key（`F-xxx \| key \| value \| source`） | 长期 |
| **C 结论** | 已证实 / ❌已否证（含证据链） | `memory/conclusions.md` | 关键词 + 向量；`[VALID]/[INVALIDATED]` 标记 | 长期，可 invalidate |
| **P 过程** | 每轮读数/命令/time | `memory/process.jsonl`（追加型，**不进向量库**） | 时间序 | 中期，可归档 |
| **S 语义** | 方向/失败模式/假设 | `memory/semantics.jsonl` | 语义召回（跨措辞） | 中期 |

**F 事实覆盖（提取自现有文档的真实基线）**：
- 计榜基线 `avg=0.6566`、`prs=[1.0,0.9336,0,1.0,0.99973,0,1.0,0.9453,0,1.0,1.0,0]`、4/12 满分、sid `6ad0a87f…`
- kernel md5 `6c4ccf36f7fa6465739a55b55c4579ba`（R12）、host `1fb812a45f84`、tiling `ed1cec1671d6`
- 形状表 `tc0/6=16 · tc3/9=15 · tc1/7=64 · tc4/10=50×3 · tc2/8=256×4 · tc5/11=200×2`
- 硬件 Ascend **910B3：20 AIC + 40 AIV**；`EIGH_UB_USABLE=188416`
- 判分口径：特征值 atol/rtol 1e-4；特征向量逐元素 tol≈`5e-3`（=`analyze_mismatch.py` 的 `RTOL=ATOL=5e-3` 同口径）；golden=`dsyevd`（D&C）
- 环境：pyvenv numpy 2.5.3 / scipy 1.18.1、node v22.22.1、CANN 9.0.0

**C 结论 10 条 ❌已否证（含族级硬去重门）**：`two-float-fma`、`mgs-full-orthogonalization`(R13–R19b)、`ldq-alignment`、`dlartg-exact-givens`、`dlaed1-deflation-sign-source`、`dstedc-secular-*`/`slaed4-*`/`laed4-*`(R23–R30)、`aiv-subblock-batch-stride`(R35)、`large-n-gm-*`(R31/R33/R34/R36/R38)、`dlarfg-householder-sign`(R38)。

**S 语义含**：M1（GM 后端假设）、M2（单份共享 workspace + 按 batch 切片 + tA/tQ 迁出 UB）、Gemini 三条路线（Kahan sytrd / dlaed3 Löwner 差商 / 终局 Rayleigh+反迭代）、失败模式（正交坍塌 / 整列符号翻转 / UB 溢出 / 仿真 GM 不可信 / 跨核写竞争）、未解问题清单。

---

## 3. `RufloLiteBridge` 实现要点

- 通过 **subprocess stdio** 连接 `/home/wzh/go/ruflo-runtime/ruflo-mcp-lite.py`（PY = `pyvenv/bin/python`）。
- **握手**：`initialize` → `notifications/initialized` → `tools/list`；成功后 `self.tools`=白名单 35 工具。
- **封装调用**：`memory_store / memory_retrieve / memory_search / embeddings_generate / embeddings_search / agent_spawn / agent_execute / agent_status / agent_list / agent_terminate`；统一 `tool(name, args)` 解析 `result.content[0].text` 为 JSON payload。
- **★ 关键环境注入**：把子进程 `HOME` / `RUFLO_LITE_CWD` 指到**沙箱内**目录（`.ruflo_home` / `.ruflo_work`）。实测：不注入时上游每个工具调用返回 `policy-state-lock-timeout`；注入后 memory/agent 族全部可用（详见 §5 探针记录）。
- **优雅回退**：进程不可写 / 握手失败 / 调用报错 / 超时（`CALL_TIMEOUT=25s`）→ `self.ok=False`，所有工具返回 `None`；`MemoryHub` 自动走**本地 TF-IDF/BM25 + bag-of-hashed-tokens 向量（dim=512，cosine）**，并读 `.index_cache.json`。
- `embeddings_generate/embeddings_search`：上游返回 `Embeddings not initialized` ⇒ 自动落到本地向量通道（设计即如此）。

## 4. `MemoryHub` 实现要点

- **`rebuild_index(push_ruflo=True)`**：从 `facts.md` / `conclusions.md` / `semantics.jsonl` / `ledger.md` **全量**构建索引；写 `.index_cache.json`；同步逐 key 推 ruflo（`memory_store`）。
  - 实测：`docs=113  ruflo=True  pushed=113  failed=0`。
- **`ingest_round(round_no, plan, rec, verdict, conclusion=None)`**：半自动抽取——
  - P：追加 `process.jsonl`（按 `(round, verdict)` 去重）；
  - F：若 `rec` 含 `avg`/`sid` 则追加 `facts.md`（按 marker 去重）；
  - S：追加 `semantics.jsonl`（按 id 去重）；
  - C：可选追加 `conclusions.md`；
  - 末尾自动 `rebuild_index`。自检（`ingest-demo`）写 P/F/S/C 全 True、索引 docs 113→117（已回滚演示数据）。
- **`retrieve_context(query, top_k=8)`**：固定检索协议——
  - **类型内检索**：F+C 各自 `BM25(0.7 主导) + 0.3·向量` 归一化融合，ruflo 命中的 key 额外 `+0.5` 加权；
  - 输出 **§上下文注入块**：`F 事实(Top)` + `C 结论(★❌已否证高亮)` + `S 语义(方向/失败模式/假设)` + 检索元信息；
  - ruflo 不可用时打印 `ruflo=fallback-local`（见 §6 对比）。
- **`redact_for_gemini(text)`**：按顺序剥离并替换——
  `邮箱→<REDACTED_EMAIL>`、`手机号（11位/分组）→<REDACTED_PHONE>`、`凭据/Key（Bearer / sk- / ghp_ / api_key= / token: / password=）→<REDACTED_KEY>`、`个人路径（Windows C:\Users\… / /mnt/c/Users/… / /home/… / /Users/…）→<REDACTED_PATH>`、`24 位 hex UID→<REDACTED_UID>`。

---

## 5. ruflo 连通性探针记录（实测，非推断）

| 步骤 | 观察 |
|---|---|
| `initialize` | ✅ 返回 `serverInfo.name=ruflo v3.0.0`，capabilities.tools |
| `tools/list` | ✅ `333 → 35` 工具白名单裁剪生效（`agent_* / memory_* / embeddings_* / workflow_* / task_*`） |
| `memory_store`（**不注入 HOME/CWD**） | ❌ `policy-state-lock-timeout`（上游 node 在非沙箱 cwd 下策略状态锁超时） |
| `memory_store`（**注入 HOME=沙箱 / CWD=沙箱**） | ✅ `{"success":true,"stored":true,"backend":"sqlite (bridge, brute-force cosine)"}` |
| `memory_retrieve / search / list / stats` | ✅ 可用（`memory_search` 后端 `HNSW + sql.js`） |
| `embeddings_generate / embeddings_search` | ⚠ `Embeddings not initialized. Run embeddings/init first.` ⇒ **本地向量回退** |
| `agent_spawn / execute / status / list / terminate` | ✅ 注册/列出/查询/终止全部成功（`agent_execute` 直接 LLM 路径需 `ANTHROPIC_API_KEY`，本机未设） |

> 结论：**memory / agent 族在「沙箱 HOME + 沙箱 CWD」注入下完全可用**；`embeddings_*` 未初始化 → 按设计回退本地向量。这满足 M5「ruflo 只管 memory/agent」的接线目标。

---

## 6. 实测运行结果（完整原始输出）

### 6.1 `python …/memory_hub.py rebuild`

```
$ /home/wzh/go/cannjudge/pyvenv/bin/python /mnt/c/Users/汪子恒/Desktop/cannjudge-subagents/t3/memory_hub.py rebuild
[rebuild] docs=113  ruflo=True  pushed=113  failed=0
[rebuild] cache -> /mnt/c/Users/汪子恒/Desktop/cannjudge-subagents/t3/.index_cache.json
EXIT=0
```

### 6.2 `python …/memory_hub.py query "eigh 当前基线 已排除路线 未解问题"`

```
# §上下文注入块 · eigh 循环记忆（query='eigh 当前基线 已排除路线 未解问题'）

## F 事实（Top）
- `F-023` `tc.path_map` = UB 路径(n≤50): tc0/3/6/9(16/15)、tc4/10(50×3) pr≈1.0；GM 路径(50<n≤128): tc1/7(**64**) pr=0.9336/0.9453；未实现(n>128): tc2/5/8/11 pr=0  ⟵ 设计草案 §3.1
- `F-053` `judge.golden` = golden = `numpy.linalg.eigh` = **`dsyevd`（分治 D&C）**，不是 `dsyev`（dsteqr）  ⟵ `CHANGELOG` §2026-10-12（三条独立证据）
- `F-072` `algo.mgs_evidence` = MGS 重正交必需：n=512 不做→`orth=1.387e-04` FAIL；做→`8.87e-06` PASS（16×）  ⟵ 交接文档 §3.3 发现 1

## C 结论（★ ❌ 为已否证，勿重踩）
- [✅成立] `C-203` **λ 判据口径（AND vs allclose）未权威确认**（旁证偏 allclose 读法 B）。  ⟵ 证据：交接文档 §5.1；旁证 `ref/run_check.py` 头注释写 allclose 语义（证据等级=旁证非权威）。
- [❌已否证] `C-105` **`dlartg-exact-givens`（去掉缩放直接算平方和 + `f==0` 符号定义）** —— Gemini 数学驳回。  ⟵ 证据：会致 FP32 溢出/下溢，`f==0` 分支符号与 LAPACK 相反会制造反号列；且在本地全绿、真机浮点差异已排除前提下，锁 n≤128 改浮点重结合**解决不了平台失配及 n>128 守卫 return 得 0 分的核心问题**。`ledger.md` R20。
- [✅成立] `C-003` **MGS 重正交必需**（Q 列正交性坍塌是失配主因）。  ⟵ 证据：n=512 不做 MGS → `orth=1.387e-04` FAIL；做 → `8.87e-06` PASS（16× 改善）。坐标 `docs/验证-正交性漂移与缓解.md`；交接文档 §3.3。
- [✅成立] `C-004` **Rayleigh 商 λ 精化必需**，且必须在 MGS **之后**（否则 λ 与输出 Q 错配）。  ⟵ 证据：n=192 λ 绝对误差 `3.05e-4` FAIL → 精化后 `3.05e-5` PASS（float32 `n·eps` 地板）。交接文档 §3.3 发现 2 / §6b。
- [✅成立] `C-002` **必须真正实现 D&C（dstedc 链），事后符号规范化无解**。  ⟵ 证据：C-001 证据③；`Ref: 验证-正交性漂移与缓解.md`。

## S 语义（方向 / 失败模式 / 假设召回）
- `S-Q-open`【hypothesis】未解问题清单 :: ① λ 判据口径（题面 atol/rtol=1e-4 的 AND vs allclose）未权威确认，旁证偏 allclose 读法 B；② n=64(tc1/7) GM 后端失配未定位；③ n>128(tc2/5/8/11) 4 个 0 分点未打通；④ 真机性能未实测（CPU 仿真无周期计数），需 910B 算力（M4）。
- `S-D-gemini-1`【direction】Gemini 路线1 · Householder sytrd 关键路径引入「Kahan 补偿累加 + FMA 级联内积」 :: 在三对角化（sytrd / dlarfg 反射子）关键路径引入 Kahan 补偿累加与 FMA 级联内积，压 λ 与 Q 的 FP32 舍入。目标：提升 n=64/128（GM 路径）的精度，把 0.9336/0.9453 推向 1.0。
- `S-M2`【hypothesis】M2 · n>128 打通 = 单份共享 workspace + 按 batch 切片 + tA/tQ 迁出 UB :: 根因两条：(1) UB 判据 8n²+4n+32>188416 ⇒ n≥154 直接 return，tA(n²)+tQ(n²) 常驻 UB 使 n=200→320KB、n=256→512KB 超限；(2) A2 每核私有切片 ws+blkIdx*wsSlots*2 ⇒ n=256 时 40 核×3.17MB≈127MB 结构不可行。方案三步（每步可独立验收）：步1 改 workspace 为单份共
- `S-D-gemini-3`【direction】Gemini 路线3 · 终局 Rayleigh 商修正 + 1 步反迭代 / Gram-Schmidt 微调（后处理提纯） :: 在 D&C 输出后做终局提纯：Rayleigh 商修正 + 1 步反迭代或 Gram-Schmidt 微调，抬升列正交性与 λ 精度。注：与本仓已证实的『Rayleigh 商必在 MGS 之后』一致（顺序不可违反）。

## 检索元信息
- 本机索引 docs=113  ruflo=ok  ruflo_hits=0
EXIT=0
```

> 说明：`ruflo_hits=0` 属**如实观察**——上游 `memory_search` 后端为 `HNSW + sql.js`，对**长中文 query** 相似度低（英语语义向量）；此时**本地 BM25 兜底**仍召回全部关键 F/C/S（对比 6.2b），验证「本机为源、ruflo 只做可重建索引」的容错设计。

### 6.2b 回退路径 `--no-ruflo`（证明不依赖 ruflo 存活）

```
$ /home/wzh/go/cannjudge/pyvenv/bin/python memory_hub.py --no-ruflo query "n=64 GM 后端 失配" --top-k 4
# §上下文注入块 · eigh 循环记忆（query='n=64 GM 后端 失配'）

## F 事实（Top）
- `F-003` `baseline.pass` = `4/12 满分`（其余为部分失配 / 0 分）  ⟵ 同上
- `F-074` `proto.ubmode` = `ubMode=0`(n≤128, UB 全驻, GM≈0) / `ubMode=1`(n>128, GM scratch 降级)  ⟵ 交接文档 §3.2

## C 结论（★ ❌ 为已否证，勿重踩）
- [✅成立] `C-201` **n=64（tc1/tc7）失配「来自 GM 后端本身」是 P0 强假设，尚未证实或否证**。  ⟵ 证据：依据：n=50 与 n=64 走同一 `M1DSolve2` 算法，唯一差别是 `TfCtx{&tM,nullptr}`(UB) vs `TfCtx{nullptr,ws}`(GM)。设计草案 §3.1。证伪实验见 §3.2（对照/定点排查/精度探针），**零平台额度**。
- [❌已否证] `C-104` **`ldq-alignment`（`aligned_n=((n+7)&~7)` 对齐步长寻址）** —— 审核驳回。  ⟵ 证据：`tQ` 仅分配 `n*n`，按 ldq 寻址必 UB 越界；执行体称任务书描述的 n>128 守卫与 aligned_n 寻址在真实 kernel 不存在 ⇒ 未实施。`ledger.md` R19。

## S 语义（方向 / 失败模式 / 假设召回）
- `S-M1`【hypothesis】M1 · n=64 失配来自 GM 后端本身（数据布局 / two-float 保真度） :: 按存储后端重排已知数据：UB 路径(n≤50) 的 tc0/3/6/9/4/10 pr≈1.0；GM 路径(50<n≤128) 的 tc1/7(n=64) pr=0.9336/0.9453。n=50 与 n=64 走同一 M1DSolve2 算法，唯一差别是 TfCtx{&tM,nullptr}(UB) vs TfCtx{nullptr,ws}(GM)。⇒ 强假设：失配来自 GM 后端本身（数据布
- `S-Q-open`【hypothesis】未解问题清单 :: ① λ 判据口径（题面 atol/rtol=1e-4 的 AND vs allclose）未权威确认，旁证偏 allclose 读法 B；② n=64(tc1/7) GM 后端失配未定位；③ n>128(tc2/5/8/11) 4 个 0 分点未打通；④ 真机性能未实测（CPU 仿真无周期计数），需 910B 算力（M4）。
- `S-M2-risk`【failure_mode】M2 风险 / 验收 / 已否证的具体方案形态 :: 风险：GM 标量访问慢（现 kernel 大量 GetValue/SetValue，迁 GM 后须改批量 DataCopyPad 否则 n=256 可能数分钟级）；平台超时（榜首 n=256 已 5.1s，先接受 Pass 优先）；精度回归（GM 往返不得引入额外 f32 截断）。验收：本地 n=256 b4 / n=200 b2 输出 pr_V==1.0（对齐 analyze_mismatch.

## 检索元信息
- 本机索引 docs=113  ruflo=fallback-local  ruflo_hits=0
EXIT=0
```

### 6.3 `python …/memory_hub.py test-redact`

```
---- BEFORE ----
联系人 zhangsan@example.com / 13800138000；key=sk-ABCDEF0123456789abcdef，token: 'Bearer abcdef123456'；提交 UID 6ad09126aad397b6d9dacd6a；个人路径 /mnt/c/Users/汪子恒/Desktop/secret.txt 与 C:\Users\林小满\a.txt。
---- AFTER ----
联系人 <REDACTED_EMAIL> / <REDACTED_PHONE>；key=<REDACTED_KEY>，token: '<REDACTED_KEY>'；提交 UID <REDACTED_UID>；个人路径 <REDACTED_PATH> 与 <REDACTED_PATH>
EXIT=0
```

> 覆盖：邮箱 / 手机号 / `sk-` & `Bearer` 凭据 / 24 位 hex UID / 含中文名的 WSL 与 Windows 个人路径 全部命中。

### 6.4 `python …/memory_hub.py status`

```
=================== memory_hub status ===================
MEMORY_DIR   : /mnt/c/Users/汪子恒/Desktop/cannjudge-subagents/t3/memory
INDEX_CACHE  : /mnt/c/Users/汪子恒/Desktop/cannjudge-subagents/t3/.index_cache.json
docs total   : 113  by_type: {'F': 49, 'C': 21, 'S': 14, 'P': 29}
source files :
    facts.md         7120
    conclusions.md   7538
    process.jsonl    9839
    semantics.jsonl  8904
ruflo bridge : ok=True reason=ok (35 tools)
ruflo tools  : 35  sample=['agent_spawn', 'agent_execute', 'agent_terminate', 'agent_status', 'agent_list', 'memory_store', 'memory_retrieve', 'memory_search']
EXIT=0
```

### 6.5 `python …/memory_hub.py test-agent`

```
[test-agent] ruflo ok = True
[test-agent] spawn -> {"success": true, "agentId": "agent-1792118486236-8e8vfq", "agentType": "researcher", "model": "sonnet", "modelRoutedBy": "router", "provider": "anthropic", "status": "registered", "createdAt": "2026-10-16T02:41:26.252Z", "note": "Agent registered for coordination. Three execution paths: (1) call agent_execute(agentId, prompt) — direct LLM call via Anthropic Messages API (requires ANTHROPIC_API_KE
[test-agent] list  -> {"agents": [{"agentId": "agent-1792118486236-8e8vfq", "agentType": "researcher", "status": "idle", "health": 1, "taskCount": 0, "createdAt": "2026-10-16T02:41:26.252Z"}], "total": 1, "filters": {}}
[test-agent] status-> {"agentId": "agent-1792118486236-8e8vfq", "agentType": "researcher", "status": "idle", "health": 1, "taskCount": 0, "createdAt": "2026-10-16T02:41:26.252Z", "lastResult": null}
[test-agent] termi -> {"success": true, "agentId": "agent-1792118486236-8e8vfq", "terminated": true, "terminatedAt": "2026-10-16T02:41:26.423Z"}
EXIT=0
```

### 6.6 `ingest_round` 自检（`ingest-demo`，跑后已回滚演示数据）

```
$ /home/wzh/go/cannjudge/pyvenv/bin/python memory_hub.py --no-ruflo ingest-demo
{
 "written": {"P": true, "F": [true, true], "S": true, "C": true},
 "index": {"docs": 117, "pushed": 0, "failed": 0, "ruflo": false,
           "cache": "/mnt/c/Users/汪子恒/Desktop/cannjudge-subagents/t3/.index_cache.json"}
}
```

> 演示写入 P/F/S/C 全部 True；索引 docs 113 → 117（+1 P +2 F +1 S +1 C 去重后）；跑后已 `cp` 回滚，重跑 `rebuild` 复归 `docs=113 / pushed=113 / failed=0`。

---

## 7. 与既有系统边界（草案 §4.3 / §5.3）

- **不接管 scheduler 机械推进**：本 M5 未改 `orchestrator.py` / `tasks.db`；仅提供记忆层 API。
- **不引 ruflo `workflow_* / task_*`**：避免与 `tasks.db` 出现双重状态源（遵守选项 B）。
- **真相源归属**：`memory/*.md`、`*.jsonl` 为唯一源；`.index_cache.json` 与 ruflo 索引均可由 `rebuild_index()` 从源**重建**（ruflo 进程/沙箱被清掉也不丢知识）。
- **失效策略**：`[INVALIDATED]` 标记 + 追加推翻说明（`conclusions.md` D 区），保留推理链。

## 8. 已知限制 / 后续建议

1. **ruflo `embeddings_*` 未初始化** → 语义向量走本地 `bag-of-hashed-tokens`（dim=512）。若后续要「跨措辞强召回」，可在 ruflo 侧 `embeddings/init` 后再切回上游；本机通道已留 `embeddings_generate/search` 封装。
2. **ruflo 长中文 query 命中率低**（§6.2 `ruflo_hits=0`）→ 当前由本地 BM25 兜底；若要提升，建议 `retrieve_context` 里将 ruflo `memory_store` 的 value 截断长度 / 语言与 query 对齐，或改用 `memory_search_unified`。
3. **沙箱 HOME 注入是必需条件**（§5）：生产接入时应把 `RUFLO_LITE_HOME` / `RUFLO_LITE_WORKDIR` 指向持久可写目录，否则上游工具调用会 `policy-state-lock-timeout`。
4. **P 过程 avg 回填**：`ledger.md` 多数轮次无 avg；仅 R12/R22 回填 0.6566、R35 回填 1.0（平台异常满分，真值 0.6566）。后续 `ingest_round` 应把每轮真实 avg 写入。

---

*END OF REPORT-M5*
