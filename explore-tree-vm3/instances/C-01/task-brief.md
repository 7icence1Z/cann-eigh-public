# verimode3 实例任务书 · C-01

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 一、验证点（本实例的全部工作范围）

- **ID**：C-01
- **波次**：W7（lstsq 编译器代码生成（10 个语义等价的布局/结构变体 → 1 批 × 10 并发））
- **标题**：batch 循环显式展开（4 个调用点）
- **待验证假设**：把 batch 循环展开成最多 4 个显式调用点（每个 batch 由独立调用点进入），可绕开编译器对“同一循环体被第二次进入”的错误代码生成
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/C-01/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
1) 改动要求：把 Process() 里 `for (uint32_t b = blk; b < mBatch; b += mUsed) { 原循环体 }` 改成：用宏 `LSTSQ_STEP(B)` 封装“if ((B) < mBatch) { PRINTF(P1); SolveOne((B), ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol); PRINTF(P9); }”，随后写 4 行 `LSTSQ_STEP(blk); LSTSQ_STEP(blk + mUsed); LSTSQ_STEP(blk + 2u*mUsed); LSTSQ_STEP(blk + 3u*mUsed);`，再保留一个从 `blk + 4u*mUsed` 起的兜底 for 循环（同样包 PRINTF）
1b) 硬性：`grep -c "PRINTF" $V/code/op_kernel/linalg_lstsq.cpp` 必须 >= 7（删 PRINTF 会真机 Runtime Error，实测教训）；且不得改数值算法（不得动 tsum_add/alpha/beta/回代/residuals 公式）
2) 合规：`cd /home/wzh/go/cannjudge/lstsq && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code` 退出码 0 且输出含“提交红线（规则1+规则2）0 违规”
3) 本地两档必须 PASS：`bash /tmp/vm3-lane/build_and_check.sh $V c01`，输出中 `[c01/b4] ... => PASS` 与 `[c01/b3] ... => PASS` 同时成立
4) 写 `$V/CHANGELOG.md`：改动摘要（含 diff 行数）/ 两档结果 / 真机预期信号 / falsifies（若平台 pr 不变能排除什么）
5) 任一不满足 → verdict=FAIL，并在 evidence 给出首个失败点

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
SRC=/home/wzh/go/cannjudge/lstsq
V=/tmp/vm3-C-01-lane/variant
rm -rf $V; mkdir -p $V
cp -r $SRC/work/v13-mixguard/code $V/code
# 按 judge 第 1 条改 $V/code/op_kernel/linalg_lstsq.cpp，然后：
cd $SRC && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code
bash /tmp/vm3-lane/build_and_check.sh $V c01
# 两档日志在 /tmp/vm3-lane/c01-b4.log 与 c01-b3.log

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/C-01/` 与 `/tmp/vm3-C-01-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 25 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/C-01/campaign.db --campaign C-01`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/C-01/result.json`（严格按下面 schema）
2. `/home/wzh/go/verimode3/instances/C-01/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/C-01/notes.md`（3~10 行：怎么测的、坑、复现命令）

## 六、result.json schema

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
  "notes": ""
}
```

## 七、并发预算（本波）

本波共 10 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
