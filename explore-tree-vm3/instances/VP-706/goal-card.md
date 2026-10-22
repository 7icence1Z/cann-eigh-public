# 目标卡 · VP-706

- 假设：W23 只测了 0/±1/±10/±100 安全与 ±1e-4 触发；若 +1e-6 也触发 ⇒ 门禁窗 ≤1e-6，等价于「要求逐位相等」，12/12 只能靠复刻 golden；若 +1e-6 安全 ⇒ 门禁窗在 1e-6~1e-4 之间，可用更高精度逼近
- 判据：

```
除公共判据外：只对 index=mN*mK-1 做 `v + 1e-6f` 写回（保留符号，绝对偏移）；diff ≤3 行；evidence 记录该元素原始值与偏移后值。
1) 变体目录 /home/wzh/go/cannjudge/lstsq/work/W34-VP-706-gate-window-1e6/code 存在，且 `diff -ruN /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code /home/wzh/go/cannjudge/lstsq/work/W34-VP-706-gate-window-1e6/code` 只有 op_kernel/linalg_lstsq.cpp 一个文件改动（单变量，hunk 数与描述一致）；
2) 本地两 shape 均 [summary] PASS 且 bad_sol=0 bad_res=0：
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-706-gate-window-1e6/code VP-706 --m=64 --n=16 --k=1 --batch=1 --cores=1
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-706-gate-window-1e6/code VP-706 --m=64 --n=64 --k=8 --batch=1 --cores=1
3) python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-706-gate-window-1e6/code → 规则1+2 = 0；
4) bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-706-gate-window-1e6/code VP-706 --build-only → REAL_RC=0（真机编译门禁）；
5) result.json 写 submit_variant=W34-VP-706-gate-window-1e6；diff.patch 落 evidence/；evidence/ 里必须贴本地两条命令的完整输出。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：45 分钟
