# verimode3 实例任务书 · VP-209

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-209
- **波次**：W17（lstsq W17 f32 精度冲刺（列主元/迭代精化/列均衡/回代补偿/重正交 + c11 靶点 + 毒值侧信道））
- **标题**：毒值数值机制候选枚举（零额度，可证伪预测）
- **待验证假设**：b3 最后元素的毒值来自一个可命名的中间量（R 对角元、回代分母、C 的最后分量或 x 的更新残差）；每个候选都能给出与「量级随 case 变化、写 0/1.0 安全」一致的可证伪预测。
- **前置依赖**：VP-206

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-209/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
J1 候选清单：至少 4 个候选机制（每个含公式与来源行号），并逐一对照 W16 毒值画像筛选。
J2 本地证据：用 f32 复刻（可复用 VP-206 的脚本）在 c0/c1/c6/c8 四个形状（batch=4）上输出 b3 最后元素与各候选中间量的数值/量级。
J3 可证伪预测：每个候选给出「下一发真机实验应观察到什么」，并标注能否与现有 W16 事实冲突（至少排除 2 个候选）。
J4 交付：instances/VP-209/evidence/candidates.md + candidates.json。
J5 判读：给出下一轮最优先的 1 个候选与其验证方法（含所需 VP 编号）。
J1-J5 全满足 → PASS。零真机额度。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
只读 submit/code 与 work/W16-V70-normV。复刻脚本可用 VP-206 的产物（若已存在则复用并从 evidence 复制）。
   候选至少覆盖：R[n-1][n-1]、1/R[n-1][n-1]、C 最后一列的最后一个分量、x[n-1] 的单步更新量 (R*x)、
   Householder 最后一列的 v_hat 分量、B 最后一行范数。
   输出：instances/VP-209/evidence/candidates.md。

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-209/` 与 `/tmp/vm3-VP-209-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 25 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-209/campaign.db --campaign VP-209`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-209/result.json`（严格按下面 schema）
2. `/home/wzh/go/verimode3/instances/VP-209/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-209/notes.md`（3~10 行：怎么测的、坑、复现命令）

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
