# 目标卡 · VP-710

- 假设：崩组 case 的 R 末对角 djj 是「非零但极小」值，xj=ubX/djj 的舍入与 golden 的 strtrs 不同；加极小下限后 nk-1 与 golden 一致
- 判据：

```
除公共判据外：:393-394 的 `(djj != 0.0f)` 改为「绝对值 > 1e-15f」；另加本地注入测试：把 R[n-1][n-1] 置 1e-20，基线得 |xj|>1e10、变体得 0（evidence/djj-inject.log 给两版读数）；diff ≤4 行。
1) 变体目录 /home/wzh/go/cannjudge/lstsq/work/W34-VP-710-djj-floor/code 存在，且 `diff -ruN /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code /home/wzh/go/cannjudge/lstsq/work/W34-VP-710-djj-floor/code` 只有 op_kernel/linalg_lstsq.cpp 一个文件改动（单变量，hunk 数与描述一致）；
2) 本地两 shape 均 [summary] PASS 且 bad_sol=0 bad_res=0：
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-710-djj-floor/code VP-710 --m=64 --n=16 --k=1 --batch=1 --cores=1
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-710-djj-floor/code VP-710 --m=64 --n=64 --k=8 --batch=1 --cores=1
3) python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-710-djj-floor/code → 规则1+2 = 0；
4) bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-710-djj-floor/code VP-710 --build-only → REAL_RC=0（真机编译门禁）；
5) result.json 写 submit_variant=W34-VP-710-djj-floor；diff.patch 落 evidence/；evidence/ 里必须贴本地两条命令的完整输出。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：45 分钟
