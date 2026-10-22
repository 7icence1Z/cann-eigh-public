# verimode3 实例任务书 · VP-14

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-14
- **波次**：W3（串行提交（单写者/幂等/配额））
- **标题**：速率闸门与配额账本
- **待验证假设**：70s 间隔 + 50/日 能被硬保证
- **前置依赖**：VP-13

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-14/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
连发 10 条：
  间隔全部 >= 70s（时间戳审计，偏差 < 1s）
  平台 used 增量 == 本地账本增量
  0 次 429

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
确定性脚本（约 11 分钟）：python3 tools/vp/vp14_rate_gate.py --count 10 --interval 70 --out /tmp/vm3-VP-14/rate-audit.json
本地 jsonl sink：审计 submit_at 相邻间隔是否全部 >= 70s（偏差 <1s）、提交数是否 10。
“平台 used 增量”一项需 platform sink（会真实写平台），本地版在结果里标 platform_check=false；
平台侧核对需另行授权后执行（不得在本实例内直连平台）。

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-14/` 与 `/tmp/vm3-VP-14-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 40 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-14/campaign.db --campaign VP-14`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-14/result.json`（严格按下面 schema）
2. `/home/wzh/go/verimode3/instances/VP-14/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-14/notes.md`（3~10 行：怎么测的、坑、复现命令）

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

本波共 6 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
