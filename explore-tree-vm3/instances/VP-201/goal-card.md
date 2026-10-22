# 目标卡 · VP-201

- 假设：在 f32 内，近奇异 R 的对角元是 c11 最后 1~2 个元素失配的根因；xGEQP3 式列主元（每次在剩余列中选范数最大者）可把 sol_worst_rel 再降一个量级并把 c11 打到 1.0。
- 判据：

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
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：25 分钟
