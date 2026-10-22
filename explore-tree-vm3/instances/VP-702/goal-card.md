# 目标卡 · VP-702

- 假设：偏差主要来自 TwoSum 的补偿项（加法路径），而非 TwoProduct；只去 tsum_add 就足以让 nk-1 命中 golden
- 判据：

```
除公共判据外：只改 tsum_add 函数体（tsum_mul 原样保留）；evidence/diff.patch 只有 1 个 hunk；与 VP-701 的源码 diff 必须只在 tsum_mul 一处不同（cmp 证明）。
1) 变体目录 /home/wzh/go/cannjudge/lstsq/work/W34-VP-702-de-2f-add-only/code 存在，且 `diff -ruN /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code /home/wzh/go/cannjudge/lstsq/work/W34-VP-702-de-2f-add-only/code` 只有 op_kernel/linalg_lstsq.cpp 一个文件改动（单变量，hunk 数与描述一致）；
2) 本地两 shape 均 [summary] PASS 且 bad_sol=0 bad_res=0：
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-702-de-2f-add-only/code VP-702 --m=64 --n=16 --k=1 --batch=1 --cores=1
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-702-de-2f-add-only/code VP-702 --m=64 --n=64 --k=8 --batch=1 --cores=1
3) python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-702-de-2f-add-only/code → 规则1+2 = 0；
4) bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-702-de-2f-add-only/code VP-702 --build-only → REAL_RC=0（真机编译门禁）；
5) result.json 写 submit_variant=W34-VP-702-de-2f-add-only；diff.patch 落 evidence/；evidence/ 里必须贴本地两条命令的完整输出。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：45 分钟
