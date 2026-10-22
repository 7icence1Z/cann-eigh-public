# verimode3 实例任务书 · VP-304

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-304
- **波次**：W19（lstsq W19 探索树驱动（K3=C[n-1][k-1] 子女节点 10 路并行；每节点产出探索卡；≤3 发真机试错））
- **标题**：n04-mgs2 · MGS2 两遍修正 Gram-Schmidt 替换 Householder（真机候选）
- **待验证假设**：Householder 的 RHS 投影在 f32 下损失精度；改用 MGS2（两遍修正 Gram-Schmidt）重建 Q/R 与 C，可把 C 的误差降一个量级（V78 的 H²=I 失败不适用于 MGS2）。
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-304/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
J1 单变量：底 V70，diff 只命中 linalg_lstsq.cpp；改动集 = QR 段整体替换为 MGS2（正交化两遍），回代/写回不变。
J2 编译 rc==0；仿真 --m=32 --n=16 --k=4 --batch=4 --cores=4 → bad_sol=0 bad_res=0。
J3 精度：batch=1 两档的 sol_worst_rel <= V70；若变差必须判 FAIL 并说明原因。
J4 正确性说明：明确写出「两遍 Gram-Schmidt 与 Householder 对合性的区别」，证明不是 V78 的重复应用。
J5 判读：c11 若 1.0 ⇒ 正交化精度是根因；若变差 ⇒ MGS2 在 f32/UB 约束下不可用。
J1-J5 全满足 → PASS。
本节点登记信息（写进 result.json 的 exploration 字段）：node_id=n04-mgs2，parent=n-qr-err。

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
底：work/W16-V70-normV/code → work/W19-V304-mgs2/code。
   骨架：为每个 j：
     第一遍：对 c=j+1..n-1 与 B 的全部列，r_jc = dot(v_j, c)（v_j 已归一）；c -= r_jc * v_j
     第二遍：重算 r2 = dot(v_j, c)；c -= r2 * v_j
     注意：MGS 需要保存 R 的上三角（可写回 AT 的 j 行）；实现约 80-120 行，允许分步落地。
   若时间不足：落地「对 C（RHS）单独做两遍 MGS 正交化」的最小版本，并在 notes 标注范围。
   构建/运行命令同 VP-303 模板（替换目录与 VP）。

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-304/` 与 `/tmp/vm3-VP-304-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 40 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-304/campaign.db --campaign VP-304`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-304/result.json`（严格按下面 schema）
2. `/home/wzh/go/verimode3/instances/VP-304/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-304/notes.md`（3~10 行：怎么测的、坑、复现命令）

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
