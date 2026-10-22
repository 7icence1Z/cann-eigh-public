# verimode3 实例任务书 · VP-802

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 〇、记忆库对照（cann-kb · 由探索树自动注入，先读再动手）

### 记忆库对照（cann-kb · 自动注入，勿手改）
- **已知**：`wave:W34:lstsq:w34-vp707-gate-window-1e3` 裁决=采信（info_gain=high）：+1e-3 绝对偏移（远超 ULP）：真机 sid 6ad95c423ff2fef7e8e8c5d0 → 9 个崩组〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W34.json〕；`wave:W34:VP-701` VP-701 去 two-float 可提交：W32-V712 仅改 linalg_lstsq.cpp 的 tsum_add/tsum_mul 函数体（纯 f3〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W31:lstsq:w31-backsub-chain-poison` 裁决=采信（info_gain=high）：根因：回代方向 j=n-1→0，sol[n*k-1] 是链起点；不置0 使其为 UB 残留（可能 NaN）⇒ 后面全〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W31.json〕
- **已排除（24h 内不要再试）**：`wave:W34:VP-706` nk-1 加 +1e-6f（变体 W34-VP-706，两 shape PASS bad_sol=0）不触发门禁 ⇒ 窗 >1e-6，非逐位相等。64x64x8〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`wave:W34:VP-707` nk-1 加 +1e-3f 不触发门禁（两 shape PASS bad_sol=0 bad_res=0 margin .342/.207）且真实生效：n16k〔/home/wzh/go/cannjudge/lstsq/explore/acs/facts.jsonl〕；`lstsq:lastslot-nan-and-div-rounding-refuted` 已排除：lstsq末槽NaN/Inf/denormal/超大值及除法舍入原因；V215将solution末行置0使8个pr=0的case跃升至0.977–0.9〔Desktop/CANNJudge-总库/CHANGELOG.md〕
- **未测**：`wave:W34:lstsq:w34-vp706-gate-window-1e6` 裁决=无效（info_gain=mid）：+1e-6 绝对偏移在 |v|~278 时 < 1 ULP（ULP≈3.05e-5）⇒ 位模式不变，真机 sid 6a〔/home/wzh/go/cannjudge/lstsq/explore/acs/master-W34.json〕
- 库规模：343 卡 / 106 边

纪律（与 §四 同等强制）：
- **已排除**里的方向 24h 内不得重试；确需复测，必须在 `result.json.exploration.summary` 写明新条件（形状/硬件/版本差异）。
- 若本实例实测与上表冲突，**以新证据为准**，但必须写 `supersedes: <card_id>` 说明推翻了哪张卡。
- 命中「无对应条目」= 新方向：按 §六 `exploration` 回灌，供下一波与主控检索。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-802
- **波次**：W35（W35 末位 ULP 扫描（nk-1 位模式 ±1/±2/±4/±8，c0 作已对齐对照））
- **标题**：W35-ULP · nk-1 位模式 -1 ULP（向 -inf 减小 1 ULP）
- **待验证假设**：若崩组 case 的 solution[nk-1] 与 golden 恰好差 1 ULP（符号 -1），则本变体让 9 个崩组 case 全部恢复 Pass，且 c0（已对齐，pr=1.0）会因此从 1.0 掉到 1 个元素失配。c0 的 pr 是方向判定的决定性对照：若 +k 后 c0 掉而崩组恢复 ⇒ 崩组差 -k；若 c0 仍 1.0 而崩组不恢复 ⇒ 差不是 k 的整数倍或不在末位。

- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-802/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
除公共判据外：只对 index=mN*mK-1 做位模式 -1 ULP 偏移（+=向+inf/值增大，-=向-inf）；diff ≤8 行；evidence/ulp-report.txt 必须给出该元素 原始bits / 新bits / 两值decimal / 差值 / 该量级 1ULP 的理论值（用 logb 或手算 2^-23*2^e）；合规 0 违规；必须同时给 c0 的 pr（唯一已对齐 case，是方向判定的对照）。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
基线 /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code；在 :404（反缩放之后、写 GM 的 DataCopyPad 之前）插入：
```c++

    // [W35] 末位 nk-1 位模式偏移：k=-1 ULP（向 -inf 减小 1 ULP）
    {
        uint32_t __i = mN * mK - 1u;
        float __v = ubSol.GetValue((int32_t)__i);
        union { uint32_t u; float f; } __cv;
        __cv.f = __v;
        uint32_t __mag = __cv.u & 0x7FFFFFFFu;
        if (__mag != 0u) {
            int __step = -1;
            if (__step > 0) { __cv.u += (uint32_t)__step; }
            else { __cv.u -= (uint32_t)(-__step); }
            ubSol.SetValue((int32_t)__i, __cv.f);
        }
    }

```
变体落 /home/wzh/go/cannjudge/lstsq/work/W35-VP-802-ulpm1/code。
⚠ 顺序纪律：必须在反缩放之后（值已是 f32 solution 的最终候选）。
本地跑 64x16x1 与 64x64x8 两 shape（bash ~/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W35-VP-802-ulpm1/code VP-802）；本地判据只要求 rc=0 且 ulp-report 的 bits 差 = 1。

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-802/` 与 `/tmp/vm3-VP-802-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 20 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-802/campaign.db --campaign VP-802`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-802/result.json`（严格按下面 schema；`exploration` 必填，缺了 L0 无法回灌）
2. `/home/wzh/go/verimode3/instances/VP-802/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-802/notes.md`（3~10 行：怎么测的、坑、复现命令）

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

- `exploration.node_id`：本实例在探索树上的节点名，建议 `vp-802-<主题>`（campaign 前缀由 L0 补）。
- `exploration.summary`：一句话可复用结论（≤300 字，含关键数值）。**这是夜间回灌进 cann-kb 的唯一正文**，含糊等于没做。
- `exploration.status`：`done`（结论闭合）/ `dead_end`（此路已死）/ `uncertain`（证据不足）。
- `submit_variant`：**若本实例产出了可提交变体，必须填 gate 的 `--variant` 名**（目录名，不带路径）。
  主控的 `10agent-mode3-hook.sh submit` 只认这个字段；留空 = 不自动入队（防手滑提交错目录）。

## 七、并发预算（本波）

本波共 2 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
