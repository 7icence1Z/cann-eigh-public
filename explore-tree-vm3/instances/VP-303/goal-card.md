# 目标卡 · VP-303

- 假设：C 的误差来自 Householder 对 RHS 的投影累加；把 3a/3b 的 w 计算与列更新改成 two-float 补偿，可在 f32 内降低 C 的误差并改善 c11。
- 判据：

```
J1 单变量：底 V70，diff 只命中 linalg_lstsq.cpp；改动集 = 3a/3b 的 w 与列更新改 two-float（QR 结构不变）。
J2 编译 rc==0；仿真 --m=32 --n=16 --k=4 --batch=4 --cores=4 → bad_sol=0 bad_res=0。
J3 精度：batch=1 两档（n=64、n=128）的 sol_worst_rel <= V70 同形状值；报告相对倍数。
J4 与 VP-204（回代补偿）区分：明确说明本变体改的是 QR 的 RHS 投影，不是回代。
J5 判读：c11 若 1.0 ⇒ QR 投影精度是根因；无变化 ⇒ C 的误差不是累加舍入可修（转 n07）。
J1-J5 全满足 → PASS。
本节点登记信息（写进 result.json 的 exploration 字段）：node_id=n03-c-compensate，parent=n-k3-c-last。

[探索树协议 · 本波强制]
1) 结束时必须写探索卡：explore/lstsq/<node_id>.md（模板见
   /mnt/c/Users/汪子恒/.reasonix/skills/Standard_Mode_Two/templates/explore-card.md，结构化事实段 ≤500 字）。
2) result.json 必须额外包含：
   "exploration": {"node_id":"<node_id>","parent":"<parent>","status":"done|dead_end|uncertain","card":"explore/lstsq/<node_id>.md","summary":"<一句话结论>"}
3) 不要自己 append ledger（并发写会断 prev_hash 链）；主控会在收集后串行登记。
4) 死路也要落卡（三件套：结论/死因/证据指针），死路卡是最高价值产出。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：30 分钟
