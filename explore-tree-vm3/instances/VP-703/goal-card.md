# 目标卡 · VP-703

- 假设：不仅累加精度要退回 f32，乘法/归约路径也必须完全标量顺序（Mul+ReduceSum 的树形归约与 BLAS 顺序不同）；两者同时改才等价于 scipy sgels 的逐列 saxpy
- 判据：

```
除公共判据外：在 VP-701 基础上把第 308 行 `if (mA >= 64u && mA < 256u)` → `if (false)`；另加 shape m=128 n=64 k=8 PASS；evidence 记录两处 diff。
1) 变体目录 /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code 存在，且 `diff -ruN /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code` 只有 op_kernel/linalg_lstsq.cpp 一个文件改动（单变量，hunk 数与描述一致）；
2) 本地两 shape 均 [summary] PASS 且 bad_sol=0 bad_res=0：
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code VP-703 --m=64 --n=16 --k=1 --batch=1 --cores=1
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code VP-703 --m=64 --n=64 --k=8 --batch=1 --cores=1
3) python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code → 规则1+2 = 0；
4) bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-703-de-2f-scalar/code VP-703 --build-only → REAL_RC=0（真机编译门禁）；
5) result.json 写 submit_variant=W34-VP-703-de-2f-scalar；diff.patch 落 evidence/；evidence/ 里必须贴本地两条命令的完整输出。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：45 分钟
