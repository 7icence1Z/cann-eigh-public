# verimode3 实例任务书 · VP-201

你是标准模式三（Standard_Mode_Three）的一个独立实例，**唯一目标**是验证下面这一条假设。
你不需要、也不得处理其它实例的验证点。

## 一、验证点（本实例的全部工作范围）

- **ID**：VP-201
- **波次**：W17（lstsq W17 f32 精度冲刺（列主元/迭代精化/列均衡/回代补偿/重正交 + c11 靶点 + 毒值侧信道））
- **标题**：V73-colpivot：Householder 列主元 QR（冲 c11=1.0）
- **待验证假设**：在 f32 内，近奇异 R 的对角元是 c11 最后 1~2 个元素失配的根因；xGEQP3 式列主元（每次在剩余列中选范数最大者）可把 sol_worst_rel 再降一个量级并把 c11 打到 1.0。
- **前置依赖**：（无）

## 二、完 成 判 据（硬门槛，先看这条）

**只有 `/home/wzh/go/verimode3/instances/VP-201/result.json` 存在且是合法 JSON，本实例才算完成。**
会话结束时若没有这个文件，编排器会判 NO_RESULT 并重跑（最多 2 次），你这一轮的工作全部作废。

禁止事项（实测踩过）：
- 不要输出 `<｜｜DSML｜｜>` / `<bash>` 之类的**文本伪工具调用**——那是模型漂移，不是执行；
- 不要只"分析一遍"就结束，必须真的跑命令、真的落文件；
- 不要等到上下文快满才写结果（每完成一条判据就先落一次 result.json）。

## 三、判据（必须逐条给出机器可判定的证据）

```
J1 单变量：`diff -ru submit/code work/W17-V73-colpivot/code` 只命中 op_kernel/linalg_lstsq.cpp；
   改动集必须且只能是「列主元选择 + AT 列交换 + perm 反置换」这一整套机制，不含其它语义改动。
J2 编译：以变体为 KERNEL_SRC 构建 rc==0（命令见 how 的模板）。
J3 数值：CPU 仿真 `--m=32 --n=16 --k=4 --batch=4 --cores=4` → bad_sol=0 且 bad_res=0。
J4 精度：在 batch=1 的两档形状（`--m=128 --n=64 --k=4 --batch=1 --cores=1` 与 `--m=256 --n=128 --k=4 --batch=1 --cores=1`）
   记录 sol_worst_rel，必须 <= V70 的 8.238e-06（同形状对照跑 V70 得到基线值），并输出 κ(R) 估计。
J5 判读：result.json 必须写明三分支归因：
   (a) c11 pr=1.0 ⇒ 近奇异 R 是 c11 根因，pivoting 是正解；
   (b) c11 不变而 c2 改善 ⇒ pivoting 只对部分形状有效；
   (c) c0/c1/c6/c8 仍全 0 ⇒ 毒点与条件数无关，必须转数值机制（转 VP-209）。
J1-J5 全满足 → PASS；J2/J3 失败 → FAIL。

```

判定规则：**只有全部判据满足才是 PASS**；任一条不满足即 FAIL；
证据不足以判定写 INCONCLUSIVE（不许猜、不许"看起来对"）。

### 执行入口（照这个跑；缺入口时先报 INCONCLUSIVE 并说明缺什么）

```
底：work/W16-V70-normV/code（已单位化 v_hat，本地 sol_worst_rel 8.238e-06）。
   cp -a work/W16-V70-normV/code work/W17-V73-colpivot/code
   只改 work/W17-V73-colpivot/code/op_kernel/linalg_lstsq.cpp 的 QR 段（约 L175-255）。
   伪代码：
     1) QR 循环开头：pj=j; best=-1; for c in [j,n): 读 AT 第 c 列 [j,m) 平方和（tsum_add）→ 若 >best 则 pj=c
     2) if (pj!=j) 交换 AT 的列 j 与 pj（用 ubC 作第二列缓冲，两次 DataCopyPad 读 + 两次写回）；perm[j]=pj
     3) 其余 Householder 逻辑不变
     4) 回代完成后：x[perm[j]] = x_tmp[j] 反置换，再写 solution
   构建/运行（通用入口 tools/build_variant.sh，只读项目树）：
     bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W17-V73-colpivot/code VP-201 --build-only
     bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W17-V73-colpivot/code VP-201 --m=32 --n=16 --k=4 --batch=4 --cores=4
   禁止修改 submit/code 与 work/W16-V70-normV；证据写 instances/VP-201/evidence/。

```

## 四、工作纪律（违反即作废）

1. **不提交**：本实例不得调用任何平台提交脚本/接口。完成验证后只写 `result.json`；
   真正的提交由 `submit/worker.py` 串行完成（唯一写者）。
2. **不越界**：只写 `/home/wzh/go/verimode3/instances/VP-201/` 与 `/tmp/vm3-VP-201-*`；不得改其它实例目录。
   **唯一例外**：`how` 里明确要求"备份 → 改 → 测 → 立即回滚"的受控配置实验（如 VP-02 的
   `group_caps`），**只允许**通过 `tools/vp/` 下自带备份/回滚/核验的脚本执行；
   禁止手写 `sed`/重定向改 yaml。完成后必须给出 `rollback_ok=true` 的证据，
   否则立即用 `channels.yaml.bak-*` 恢复并判 FAIL。
3. **可复现**：每条结论必须附命令与输出片段（写进 evidence），别人能照着重跑。
4. **并发纪律**：调用任何模型通道必须经 `gate/lease.py`（不得裸调 base_url）；
   thinking 模型 `max_tokens >= 4096`；不要用 `fleet` 跑批评者（实测会卡死）。
5. **成本**：本实例预算约 25 分钟；超预算先落 INCONCLUSIVE + 剩余待办，不要硬撑。
6. **状态机**：如走完整 P0-P6，请用 `mode3/engine/mode3_engine.py --db /home/wzh/go/verimode3/instances/VP-201/campaign.db --campaign VP-201`
   （init → transition 合法迁移；终止用 check-termination）。
7. **STOP**：每完成一条判据，检查 `/home/wzh/go/verimode3/STOP` 是否存在；存在则立即把已有证据落 `result.json`
   （未覆盖的判据写 INCONCLUSIVE）并结束会话——不要继续跑长实验。

## 五、产物（缺一不可）

1. `/home/wzh/go/verimode3/instances/VP-201/result.json`（严格按下面 schema）
2. `/home/wzh/go/verimode3/instances/VP-201/evidence/`（原始输出：日志、json、截图文本）
3. `/home/wzh/go/verimode3/instances/VP-201/notes.md`（3~10 行：怎么测的、坑、复现命令）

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
