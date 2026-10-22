# 目标卡 · VP-202

- 假设：c11 的 1~2 个元素误差来自一次 QR 的舍入；用残差 r=b-Ax 做一次迭代精化（把 r 当作新 RHS 再跑一遍 QR+回代求 δ）可把 sol_worst_rel 再降 2 倍以上。
- 判据：

```
J1 单变量：diff 只命中 linalg_lstsq.cpp，改动集 = 「求 x 后算 r + 用 r 重跑一次 QR/回代 + x+=δ」。
J2 编译 rc==0。
J3 数值：--m=32 --n=16 --k=4 --batch=4 --cores=4 → bad_sol=0 bad_res=0。
J4 精度：batch=1 两档形状的 sol_worst_rel 必须 <= 0.6 * V70 同形状值；并报告 wall_ms 相对 V70 的倍数。
J5 超时风险：给出 time 预算（batch=4/cores=4 与 batch=1 两档），若预估 > 120s 必须在 result.json 标 RISK。
J6 判读：c11=1.0 ⇒ 精度瓶颈确认；无变化 ⇒ 误差不是一次舍入可修正（转 VP-209）。
J1-J6 全满足 → PASS。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：30 分钟
