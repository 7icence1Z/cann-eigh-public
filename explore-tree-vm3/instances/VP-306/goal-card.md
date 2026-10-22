# 目标卡 · VP-306

- 假设：V76 列均衡（本地 n64 改善 3.12x）与 K3 探针可组合：列均衡降低 C 的误差，同时探针读出 C 的量级，一发同时回答「列均衡是否有效」与「毒值是否随之变化」。
- 判据：

```
J1 单变量：底 work/W17-V76-colscale（已有），仅新增 C bits 打印；diff 只命中 linalg_lstsq.cpp。
J2 编译 rc==0；仿真 --m=32 --n=16 --k=4 --batch=4 --cores=4 → bad_sol=0 bad_res=0。
J3 数值等价：与 V76 的 sol 逐位相同（探针不改数值）。
J4 记录 4 形状的 C bits；与 VP-301 的 V70 值对比（列均衡后 C 是否变化）。
J5 判读：c11 提升 ⇒ 列均衡有效；C bits 变化 ⇒ 毒值与列尺度相关（重要线索）。
J1-J5 全满足 → PASS。
本节点登记信息（写进 result.json 的 exploration 字段）：node_id=n06-colscale-probe，parent=n-k3-c-last。

[探索树协议 · 本波强制]
1) 结束时必须写探索卡：explore/lstsq/<node_id>.md（模板见
   /mnt/c/Users/汪子恒/.reasonix/skills/Standard_Mode_Two/templates/explore-card.md，结构化事实段 ≤500 字）。
2) result.json 必须额外包含：
   "exploration": {"node_id":"<node_id>","parent":"<parent>","status":"done|dead_end|uncertain","card":"explore/lstsq/<node_id>.md","summary":"<一句话结论>"}
3) 不要自己 append ledger（并发写会断 prev_hash 链）；主控会在收集后串行登记。
4) 死路也要落卡（三件套：结论/死因/证据指针），死路卡是最高价值产出。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：20 分钟
