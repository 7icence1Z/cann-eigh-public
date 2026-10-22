# verimode3 实例任务书 · W9-B5

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 一、验证点（本实例的全部工作范围）

- **ID**：W9-B5
- **波次**：W9（lstsq solution 写入塌缩（单核整块写 / 基址重建 / 地址诊断 → 3 并发））
- **标题**：每 batch 重建局部 GlobalTensor 基址
- **待验证假设**：`mSolGm[solBase]` 的 operator[] 是失效点，指针基址写法可绕过
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/W9-B5/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
1) 差异审查：`diff -u /home/wzh/go/cannjudge/lstsq/submit/code/op_kernel/linalg_lstsq.cpp $V/code/op_kernel/linalg_lstsq.cpp` 与 host 同名文件；只能出现本 VP 规定改动，额外 hunk ⇒ FAIL。
2) 合规：`python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py $V/code` 退出码 0。
3) 编译：`bash /tmp/vm3-lane/build_and_check.sh $V w9b5`；两份日志都含 `[3/3] 运行` 且无 `error:`/`undefined reference`；本地对拍只记录不作判据。
4) PRINTF 条数 >= 1。
5) 落盘：`instances/W9-B5/result.json`（含 `"variant": "W9-B5-rebind-gt"`、verdict、evidence>=3）+ notes.md + evidence/。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
V=/home/wzh/go/cannjudge/lstsq/work/W9-B5-rebind-gt
cd /home/wzh/go/cannjudge/lstsq
diff -u submit/code/op_kernel/linalg_lstsq.cpp $V/code/op_kernel/linalg_lstsq.cpp | tee /tmp/w9b5-diff.txt
/home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code
bash /tmp/vm3-lane/build_and_check.sh $V w9b5

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/W9-B5/` 与 `/tmp/vm3-W9-B5-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 8 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/W9-B5/campaign.db --campaign W9-B5`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/W9-B5/result.json`（严格按下面 schema）
2. `/home/wzh/go/verimode3/instances/W9-B5/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/W9-B5/notes.md`（3~10 行：怎么测的、坑、复现命令）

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

本波共 3 个实例并行，每个实例内部最多 6 个批评者并发 ⇒
**所有实例共享 gate/lease.py 的中央租约**。你的第 7 个并发请求会排队，
这是设计行为，不要为此改成串行、也不要绕过租约。
