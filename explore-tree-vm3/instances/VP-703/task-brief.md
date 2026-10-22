# verimode3 实例任务书 · VP-703

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 〇、记忆库对照（cann-kb · 由探索树自动注入，先读再动手）

### 记忆库对照（cann-kb · 自动注入，勿手改）
- **已知**：`wave:W27:VP-651` QR 点积整段向量化（mA>=64 用 Mul+ReduceSum）：真机 time 555,540→97,078µs（-82.5%，c2 -85.8%、c5 〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W27:VP-652` 分 case 门控（64<=mA<256 向量化，mA>=256 标量）：time 555,140→403,970µs（-27.3%，c1/c7 -59.8%、〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W25:lstsq:w25-l6-bottleneck` 裁决=采信（info_gain=high）：Axpy 后剩余=3.665 ns/step 标量链；c2 上 QR 点积 L269-271 占 91.63%、DM〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W25.json〕
- **已排除（24h 内不要再试）**：`eigh:device-x86-f32-divergence-hypothesis` 已排除：真机与x86存在f32基础算子差异的推论；真机侧信道探针实测two-float基础算子bad=4，与x86完全一致。〔Desktop/CANNJudge-总库/01-核心资产/eigh工程/CHANGELOG.md〕；`wave:W25:VP-616` TransposeGm(submit/code L2521)=4n² 次 GM 标量(n=200:160000)，改行块 DataCopyPad(CB=8：ZB〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W25:VP-614` eigh n=200 分块变体 W25-V614-n200tile 打包为 gate 候选：底 vN200opt(936c99bc)+R=80 行块搬，diff〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕
- **未测**：`wave:W33:lstsq:w33-vp607-reducesum-scalar` 裁决=否证（info_gain=high）：ReduceSum→标量累加：真机 sid 6ad8c5f8 c0=1.0、c2=0.99609、但 c11 从 0〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W33.json〕；`wave:W33:lstsq:w33-vp602-vecgate-off` 裁决=未验证（info_gain=mid）：关 mA∈[64,256) 门控：本地两 shape PASS，且仿真 wall_ms 反降 41.6%（tikic〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W33.json〕；`wave:W24:eigh:w24-e4-r-scan` 裁决=采信（info_gain=high）：无 const R（两处魔数 16）；DMA 收益上限 0.016%≪1% 阈值（VP-609/J4 预期表）；下一〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W24.json〕
- 库规模：323 卡 / 106 边

纪律（与 §四 同等强制）：
- **已排除**里的方向 24h 内不得重试；确需复测，必须在 `result.json.exploration.summary` 写明新条件（形状/硬件/版本差异）。
- 若本实例实测与上表冲突，**以新证据为准**，但必须写 `supersedes: <card_id>` 说明推翻了哪张卡。
- 命中「无对应条目」= 新方向：按 §六 `exploration` 回灌，供下一波与主控检索。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-703
- **波次**：W34（W34 精度方向反转（de-two-float 复刻纯 f32 golden）+ 门禁窗标定 + pinv 比对（2 并发 × 5 批））
- **标题**：A3 · 去 two-float + 关 64..256 向量门控（纯标量纯 f32）
- **待验证假设**：不仅累加精度要退回 f32，乘法/归约路径也必须完全标量顺序（Mul+ReduceSum 的树形归约与 BLAS 顺序不同）；两者同时改才等价于 scipy sgels 的逐列 saxpy
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-703/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
除公共判据外：在 VP-701 基础上把第 308 行 `if (mA >= 64u && mA < 256u)` → `if (false)`；另加 shape m=128 n=64 k=8 PASS；evidence 记录两处 diff。
1) 变体目录 /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code 存在，且 `diff -ruN /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code` 只有 op_kernel/linalg_lstsq.cpp 一个文件改动（单变量，hunk 数与描述一致）；
2) 本地两 shape 均 [summary] PASS 且 bad_sol=0 bad_res=0：
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code VP-703 --m=64 --n=16 --k=1 --batch=1 --cores=1
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code VP-703 --m=64 --n=64 --k=8 --batch=1 --cores=1
3) python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code → 规则1+2 = 0；
4) bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code VP-703 --build-only → REAL_RC=0（真机编译门禁）；
5) result.json 写 submit_variant=W34-VP-703-de-2f-scalar；diff.patch 落 evidence/；evidence/ 里必须贴本地两条命令的完整输出。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
基线 /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code；两处改动：
  1) tsum_add/tsum_mul 同 VP-701 退回纯 f32；
  2) 第 308 行门控改 `if (false)`（走 else 的 tsum_mul 标量分支）。
变体落 /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code。
本地额外形状：--m=128 --n=64 --k=8 --batch=1 --cores=1。
这是 W33 VP-602（只关门控）+ VP-609（全标量但仍双字）的正交组合，从未测过。

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-703/` 与 `/tmp/vm3-VP-703-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 45 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-703/campaign.db --campaign VP-703`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-703/result.json`（严格按下面 schema；`exploration` 必填，缺了 L0 无法回灌）
2. `/home/wzh/go/verimode3/instances/VP-703/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-703/notes.md`（3~10 行：怎么测的、坑、复现命令）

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

- `exploration.node_id`：本实例在探索树上的节点名，建议 `vp-703-<主题>`（campaign 前缀由 L0 补）。
- `exploration.summary`：一句话可复用结论（≤300 字，含关键数值）。**这是夜间回灌进 cann-kb 的唯一正文**，含糊等于没做。
- `exploration.status`：`done`（结论闭合）/ `dead_end`（此路已死）/ `uncertain`（证据不足）。
- `submit_variant`：**若本实例产出了可提交变体，必须填 gate 的 `--variant` 名**（目录名，不带路径）。
  主控的 `10agent-mode3-hook.sh submit` 只认这个字段；留空 = 不自动入队（防手滑提交错目录）。

## 七、并发预算（本波）

本波共 2 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
