# 目标卡 · VP-701

- 假设：golden=scipy sgels（纯 f32 BLAS）不用双字累加；V712 全程 TwoSum/Dekker 反而比 golden 更精确，导致 nk-1 落在 W23 实测的「原值附近极窄邻域」→ 整 case 0。把两处补偿累加退回纯 f32 后，nk-1 应与 golden 逐位相等，崩组 9 个 case 恢复 Pass
- 判据：

```
除公共判据外：只改两个函数体（tsum_add 变成 `sum += x; comp = 0.0f;`；tsum_mul 变成 `sum += a*b; comp = 0.0f;`），其余一行不动；evidence/diff.patch 必须只有这 2 个 hunk；grep 证明再无 TwoSum/Dekker 残留（除注释）。
1) 变体目录 /home/wzh/go/cannjudge/lstsq/work/W34-VP-701-de-2f-all/code 存在，且 `diff -ruN /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code /home/wzh/go/cannjudge/lstsq/work/W34-VP-701-de-2f-all/code` 只有 op_kernel/linalg_lstsq.cpp 一个文件改动（单变量，hunk 数与描述一致）；
2) 本地两 shape 均 [summary] PASS 且 bad_sol=0 bad_res=0：
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-701-de-2f-all/code VP-701 --m=64 --n=16 --k=1 --batch=1 --cores=1
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-701-de-2f-all/code VP-701 --m=64 --n=64 --k=8 --batch=1 --cores=1
3) python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-701-de-2f-all/code → 规则1+2 = 0；
4) bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-701-de-2f-all/code VP-701 --build-only → REAL_RC=0（真机编译门禁）；
5) result.json 写 submit_variant=W34-VP-701-de-2f-all；diff.patch 落 evidence/；evidence/ 里必须贴本地两条命令的完整输出。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：45 分钟
