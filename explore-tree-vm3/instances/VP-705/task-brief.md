# verimode3 实例任务书 · VP-705

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 〇、记忆库对照（cann-kb · 由探索树自动注入，先读再动手）

### 记忆库对照（cann-kb · 自动注入，勿手改）
- **已知**：`wave:W23:VP-504` 列均衡+置 nk-1=0 在 n*k=3072 复现 27-45 个超容差元素（≈平台 29），但按行均匀、按列不聚集（KS p=0.38-0.90，末 10 〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`lstsq:judge-criteria-and-local-qr` lstsq 要求 12 个 testcase 的 solution 与 residuals 均满足 atol≤1e-4 且 rtol≤1e-4 全 Pass 才〔Desktop/CANNJudge-总库/01-核心资产/lstsq工程/notes/goal-card.md〕；`eigh:eval-metric-and-sim-baseline` eigh 平台判分口径为 rtol=atol=5e-3（THRESH=1e-4）下逐列符号匹配率 precision_ratio，12 个测试点全 Pass 为〔Desktop/CANNJudge-总库/01-核心资产/eigh工程/discussion/brief-n24-port.md〕
- **已排除（24h 内不要再试）**：`wave:W23:VP-503` 去 tsum_add 补偿的 LAPACK 朴素顺序（K1）使 nk-1 误差上升：消融量化 rel ×2.6~4.6、失配元素 ×2.9~7；dlarfg 的〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W25:VP-614` eigh n=200 分块变体 W25-V614-n200tile 打包为 gate 候选：底 vN200opt(936c99bc)+R=80 行块搬，diff〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W24:VP-607` n=64 pairs(gap=1e-7) 12 seeds：er=7.53%(对应tc1/tc7的6.6%)，反号仅4/768=0.52%，失配元素100%落在〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕
- **未测**：`wave:W19:n-lastslot-c-error` 裁决=存疑（info_gain=none）：NO_RESULT：仅本地元素级定位计划；五条数值路径已由 n03/n04/n05/V216 排除。；下一步：先跑零〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W19.json〕
- 库规模：323 卡 / 106 边

纪律（与 §四 同等强制）：
- **已排除**里的方向 24h 内不得重试；确需复测，必须在 `result.json.exploration.summary` 写明新条件（形状/硬件/版本差异）。
- 若本实例实测与上表冲突，**以新证据为准**，但必须写 `supersedes: <card_id>` 说明推翻了哪张卡。
- 命中「无对应条目」= 新方向：按 §六 `exploration` 回灌，供下一波与主控检索。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-705
- **波次**：W34（W34 精度方向反转（de-two-float 复刻纯 f32 golden）+ 门禁窗标定 + pinv 比对（2 并发 × 5 批））
- **标题**：B2 · c2 剩余 12 个元素级定位（0 额度）
- **待验证假设**：c2（total=3072=V712 pr 0.996094=3060/3072）剩余 12 个失配元素全部落在 solution 的同一列（RHS c），说明偏差来自该列的 QᵀB 施加顺序而非 A 的分解
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-705/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
产出 evidence/c2-mismatch.json：n=256 k=12 m=320 batch=1 seed=7 下逐元素对比 f64 golden（atol=rtol=1e-4），列出每个超容差元素的 (sol_idx, row, col, got, want, rel, 超容差倍数)，并按列号分组统计；judge 要求 json 存在、字段完整、元素数 ≥1，且给出「列号分布」结论（是否同列）。
1) 变体目录 /home/wzh/go/cannjudge/lstsq/work/W34-VP-705-c2-localize/code 存在，且 `diff -ruN /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code /home/wzh/go/cannjudge/lstsq/work/W34-VP-705-c2-localize/code` 只有 op_kernel/linalg_lstsq.cpp 一个文件改动（单变量，hunk 数与描述一致）；
2) 本地两 shape 均 [summary] PASS 且 bad_sol=0 bad_res=0：
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-705-c2-localize/code VP-705 --m=64 --n=16 --k=1 --batch=1 --cores=1
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-705-c2-localize/code VP-705 --m=64 --n=64 --k=8 --batch=1 --cores=1
3) python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-705-c2-localize/code → 规则1+2 = 0；
4) bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-705-c2-localize/code VP-705 --build-only → REAL_RC=0（真机编译门禁）；
5) result.json 写 submit_variant=W34-VP-705-c2-localize；diff.patch 落 evidence/；evidence/ 里必须贴本地两条命令的完整输出。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
基线即 /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code（不改代码）。
若 harness 支持 --dump：LSTSQ_KERNEL_SRC=/home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code/op_kernel/linalg_lstsq.cpp LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-705 bash /home/wzh/go/cannjudge/lstsq/local/cpu_sim/build_and_run_lstsq.sh --m=320 --n=256 --k=12 --batch=1 --cores=1
否则在 /tmp 复制 cpu_sim_main.cpp，加逐元素打印（只改 /tmp 副本）。
变体目录只放 report：/home/wzh/go/cannjudge/lstsq/work/W34-VP-705-c2-localize/。
注意内存：n=256 的 sim 约 1-2GB，batch=1 安全。
产出 evidence/c2-mismatch.json + evidence/c2-hist.txt。

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-705/` 与 `/tmp/vm3-VP-705-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 40 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-705/campaign.db --campaign VP-705`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-705/result.json`（严格按下面 schema；`exploration` 必填，缺了 L0 无法回灌）
2. `/home/wzh/go/verimode3/instances/VP-705/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-705/notes.md`（3~10 行：怎么测的、坑、复现命令）

## 六、result.json schema（`exploration` 是回灌契约，必填）

```json
{
  "vp": "VP-xx",
  "verdict": "PASS | FAIL | INCONCLUSIVE",
  "evidence": [
    "可复现的命令/数值/计数，每条一行"
  ],
  "artifacts": [
    "instances/VP-xx/xxx.json"
  ],
  "cost_tokens_est": 0,
  "notes": "",
  "submit_variant": "<可提交时必填：gate --variant 的目录名，如 W25-V620-baseline；不提交则留空>",
  "exploration": {
    "node_id": "<campaign>:<topic>，如 lstsq:vp-501-n200-opt（必填，L0 吸收用）",
    "parent": "<已有 node_id 或 root>",
    "status": "done | dead_end | uncertain",
    "summary": "≤300 字可复用结论（含关键数值/否定词）；L0 原样吸收为事实，也是次日 KB 卡",
    "card": "explore/lstsq/<node_id>.md（可选）"
  }
}
```

- `exploration.node_id`：本实例在探索树上的节点名，建议 `vp-705-<主题>`（campaign 前缀由 L0 补）。
- `exploration.summary`：一句话可复用结论（≤300 字，含关键数值）。**这是夜间回灌进 cann-kb 的唯一正文**，含糊等于没做。
- `exploration.status`：`done`（结论闭合）/ `dead_end`（此路已死）/ `uncertain`（证据不足）。
- `submit_variant`：**若本实例产出了可提交变体，必须填 gate 的 `--variant` 名**（目录名，不带路径）。
  主控的 `10agent-mode3-hook.sh submit` 只认这个字段；留空 = 不自动入队（防手滑提交错目录）。

## 七、并发预算（本波）

本波共 2 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
