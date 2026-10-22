# verimode3 实例任务书 · VP-701

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 〇、记忆库对照（cann-kb · 由探索树自动注入，先读再动手）

### 记忆库对照（cann-kb · 自动注入，勿手改）
- **已知**：`lstsq:gate-window-probe-6shot` 门禁测绘 6 发定论：ubSol[nk−1]/solution[n*k-1] 取 0/±1/+10/+100/2×原值/4×原值 全部安全（8 case=tot〔Desktop/CANNJudge-总库/05-真机与W15-20261019/交接与快照/lstsq-W23-交接-20261020.md〕；`wave:W24:VP-602` 只对 solution[nk-1] 走 two-float（dfDiv+dfMul），其余 f32：8 shape（至 384×192，含 batch=2）实测〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`lstsq:lastslot-f32-golden-and-gate` lstsq唯一缺口为solution[n*k-1]与纯f32 golden不符触发整case 0（n-lastslot-trigger具11/12真机证据），所〔Desktop/CANNJudge-总库/CHANGELOG.md〕
- **已排除（24h 内不要再试）**：`wave:W24:VP-601` sgeqp3 列主元 QR 家族否证（f32 复刻，36 组=6 shape×3 seed×两序，cond=1e3）。K0=V228 已与 kernel 对拍。〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W23:VP-502` nk-1 误差分解：只把 R 对角用 f64 算，nk-1 误差仅降 0.7%（逐 case 0.19x-4.91x，中位 1.27x，4/6 shape 反而〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W23:VP-511` SVD/QR 家族签名区分力否证：nk-1 那一格对任何 golden 必失配（V228 写 0，真值 3.1–224，容差 ~1e-4|g|）⇒ 零区分力。n〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕
- **未测**：`wave:W25:VP-619` R=32 与 V228 仅差两行 R 常量(8u→32u)，编译 rc=0、UB 19968B、两 shape solution/residuals 逐位相同(〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕
- 库规模：323 卡 / 106 边

纪律（与 §四 同等强制）：
- **已排除**里的方向 24h 内不得重试；确需复测，必须在 `result.json.exploration.summary` 写明新条件（形状/硬件/版本差异）。
- 若本实例实测与上表冲突，**以新证据为准**，但必须写 `supersedes: <card_id>` 说明推翻了哪张卡。
- 命中「无对应条目」= 新方向：按 §六 `exploration` 回灌，供下一波与主控检索。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-701
- **波次**：W34（W34 精度方向反转（de-two-float 复刻纯 f32 golden）+ 门禁窗标定 + pinv 比对（2 并发 × 5 批））
- **标题**：A1 · 全部去 two-float（tsum_add/tsum_mul 退回纯 f32）
- **待验证假设**：golden=scipy sgels（纯 f32 BLAS）不用双字累加；V712 全程 TwoSum/Dekker 反而比 golden 更精确，导致 nk-1 落在 W23 实测的「原值附近极窄邻域」→ 整 case 0。把两处补偿累加退回纯 f32 后，nk-1 应与 golden 逐位相等，崩组 9 个 case 恢复 Pass
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-701/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
除公共判据外：只改两个函数体（tsum_add 变成 `sum += x; comp = 0.0f;`；tsum_mul 变成 `sum += a*b; comp = 0.0f;`），其余一行不动；evidence/diff.patch 必须只有这 2 个 hunk；grep 证明再无 TwoSum/Dekker 残留（除注释）。
1) 变体目录 /home/wzh/go/cannjudge/lstsq/work/W34-VP-701-de-2f-all/code 存在，且 `diff -ruN /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code /home/wzh/go/cannjudge/lstsq/work/W34-VP-701-de-2f-all/code` 只有 op_kernel/linalg_lstsq.cpp 一个文件改动（单变量，hunk 数与描述一致）；
2) 本地两 shape 均 [summary] PASS 且 bad_sol=0 bad_res=0：
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-701-de-2f-all/code VP-701 --m=64 --n=16 --k=1 --batch=1 --cores=1
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-701-de-2f-all/code VP-701 --m=64 --n=64 --k=8 --batch=1 --cores=1
3) python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-701-de-2f-all/code → 规则1+2 = 0；
4) bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-701-de-2f-all/code VP-701 --build-only → REAL_RC=0（真机编译门禁）；
5) result.json 写 submit_variant=W34-VP-701-de-2f-all；diff.patch 落 evidence/；evidence/ 里必须贴本地两条命令的完整输出。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
基线 /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code（V712，不置 0）。
文件 op_kernel/linalg_lstsq.cpp 第 19-23 行 tsum_add、第 31-43 行 tsum_mul：
  tsum_add → `sum += x; comp = 0.0f;`（保留函数签名）
  tsum_mul → `sum += a * b; comp = 0.0f;`
其余（dlapy2、列均衡、tau 形式、Axpy、回代、residuals）一律不动。
变体落 /home/wzh/go/cannjudge/lstsq/work/W34-VP-701-de-2f-all/code（cp -r 基线 4 文件后只改 kernel）。
真机读数由主控提交后读；本实例判 PASS 只表示「变体正确、可提交」。
预期若假设成立：崩组 c1/c3..c10 从 0 恢复到 ~0.998 以上，c0/c2/c11 精度可能同时变化。

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-701/` 与 `/tmp/vm3-VP-701-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 45 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-701/campaign.db --campaign VP-701`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-701/result.json`（严格按下面 schema；`exploration` 必填，缺了 L0 无法回灌）
2. `/home/wzh/go/verimode3/instances/VP-701/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-701/notes.md`（3~10 行：怎么测的、坑、复现命令）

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

- `exploration.node_id`：本实例在探索树上的节点名，建议 `vp-701-<主题>`（campaign 前缀由 L0 补）。
- `exploration.summary`：一句话可复用结论（≤300 字，含关键数值）。**这是夜间回灌进 cann-kb 的唯一正文**，含糊等于没做。
- `exploration.status`：`done`（结论闭合）/ `dead_end`（此路已死）/ `uncertain`（证据不足）。
- `submit_variant`：**若本实例产出了可提交变体，必须填 gate 的 `--variant` 名**（目录名，不带路径）。
  主控的 `10agent-mode3-hook.sh submit` 只认这个字段；留空 = 不自动入队（防手滑提交错目录）。

## 七、并发预算（本波）

本波共 2 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
