# verimode3 实例任务书 · VP-301

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-301
- **波次**：W19（lstsq W19 探索树驱动（K3=C[n-1][k-1] 子女节点 10 路并行；每节点产出探索卡；≤3 发真机试错））
- **标题**：n01-c-bits · C 最后一列分量位模式探针（真机 1 发）
- **待验证假设**：b3 的毒值就是 QR 后 C 的最后一个分量 C[n-1][k-1]；读出它的位模式即可直接验证 K3，且打印本身不改变数值。
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-301/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
J1 单变量：底 work/W16-V70-normV，diff 只命中 linalg_lstsq.cpp；新增代码只在 QR 结束后、回代前，
   对 b==batch-1 打印 BT[k-1][n-1] 的位模式与十进制值；不写任何输出缓冲区。
J2 编译 rc==0；CPU 仿真 --m=32 --n=16 --k=4 --batch=4 --cores=4 不崩，PRINTF 出现。
J3 数值等价：与 V70 的 sol 逐位相同（/tmp dump harness 对照，diff 为空）。
J4 记录 4 个形状的 bits（c0/c6 nk=16、c1 nk=128、c8 nk=768），并与 VP-209 的本地复刻值对照（量级是否一致）。
J5 判读：写出「读到的 bits 若落在 [0.2,1.0] 且指数正常 ⇒ K3 确认」等三分支。
J1-J5 全满足 → PASS。
本节点登记信息（写进 result.json 的 exploration 字段）：node_id=n01-c-bits，parent=n-k3-c-last。

[探索树协议 · 本波强制]
1) 结束时必须写探索卡：explore/lstsq/<node_id>.md（模板见
   /mnt/c/Users/汪子恒/.reasonix/skills/Standard_Mode_Two/templates/explore-card.md，结构化事实段 ≤500 字）。
2) result.json 必须额外包含：
   "exploration": {"node_id":"<node_id>","parent":"<parent>","status":"done|dead_end|uncertain","card":"explore/lstsq/<node_id>.md","summary":"<一句话结论>"}
3) 不要自己 append ledger（并发写会断 prev_hash 链）；主控会在收集后串行登记。
4) 死路也要落卡（三件套：结论/死因/证据指针），死路卡是最高价值产出。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
底：work/W16-V70-normV/code → work/W19-V301-cbits/code。
   位置：QR 循环结束后（V70 约 L255-259），4) 回代之前。
   骨架：
     if (b + 1u == mBatch) {
       AscendC::DataCopyPad(ubC, mWs[btBase + (uint64_t)(mK-1)*mMp], cpCol, pad0);
       SetFlag/WaitFlag(MTE2_S);
       float cv = ubC.GetValue(mN-1);
       int32_t bits = *(int32_t*)&cv;
       AscendC::PRINTF("CBITS b=%d bits=%d val=%f\n", (int32_t)b, bits, cv);
     }
   构建/运行：
     bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W19-V301-cbits/code VP-301 --build-only
     bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W19-V301-cbits/code VP-301 --m=32 --n=16 --k=4 --batch=4 --cores=4
   证据：diff.txt / build.log / sim_b4.log / cbits.log / reading.md。

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-301/` 与 `/tmp/vm3-VP-301-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 25 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-301/campaign.db --campaign VP-301`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-301/result.json`（严格按下面 schema）
2. `/home/wzh/go/verimode3/instances/VP-301/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-301/notes.md`（3~10 行：怎么测的、坑、复现命令）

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
