# 目标卡 · VP-304

- 假设：Householder 的 RHS 投影在 f32 下损失精度；改用 MGS2（两遍修正 Gram-Schmidt）重建 Q/R 与 C，可把 C 的误差降一个量级（V78 的 H²=I 失败不适用于 MGS2）。
- 判据：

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
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：40 分钟
