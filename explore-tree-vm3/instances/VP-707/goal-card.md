# 目标卡 · VP-707

- 假设：与 1e-6 配合二分门禁窗：若 1e-3 安全而 1e-4 触发 ⇒ 窗在 1e-4~1e-3；若 1e-3 也触发 ⇒ 窗 ≥1e-3（与「逐位」假设冲突，需重解 W23 卡）
- 判据：

```
除公共判据外：只对 index=mN*mK-1 做 `v + 1e-3f`；diff ≤3 行；与 VP-706 的源码 diff 只有常量不同（cmp 证明）。
1) 变体目录 /home/wzh/go/cannjudge/lstsq/work/W34-VP-707-gate-window-1e3/code 存在，且 `diff -ruN /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code /home/wzh/go/cannjudge/lstsq/work/W34-VP-707-gate-window-1e3/code` 只有 op_kernel/linalg_lstsq.cpp 一个文件改动（单变量，hunk 数与描述一致）；
2) 本地两 shape 均 [summary] PASS 且 bad_sol=0 bad_res=0：
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-707-gate-window-1e3/code VP-707 --m=64 --n=16 --k=1 --batch=1 --cores=1
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-707-gate-window-1e3/code VP-707 --m=64 --n=64 --k=8 --batch=1 --cores=1
3) python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-707-gate-window-1e3/code → 规则1+2 = 0；
4) bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-707-gate-window-1e3/code VP-707 --build-only → REAL_RC=0（真机编译门禁）；
5) result.json 写 submit_variant=W34-VP-707-gate-window-1e3；diff.patch 落 evidence/；evidence/ 里必须贴本地两条命令的完整输出。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：45 分钟
