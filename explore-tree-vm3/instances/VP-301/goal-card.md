# 目标卡 · VP-301

- 假设：b3 的毒值就是 QR 后 C 的最后一个分量 C[n-1][k-1]；读出它的位模式即可直接验证 K3，且打印本身不改变数值。
- 判据：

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
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
