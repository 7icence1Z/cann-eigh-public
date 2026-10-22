# 目标卡 · VP-705

- 假设：c2（total=3072=V712 pr 0.996094=3060/3072）剩余 12 个失配元素全部落在 solution 的同一列（RHS c），说明偏差来自该列的 QᵀB 施加顺序而非 A 的分解
- 判据：

```
产出 evidence/c2-mismatch.json：n=256 k=12 m=320 batch=1 seed=7 下逐元素对比 f64 golden（atol=rtol=1e-4），列出每个超容差元素的 (sol_idx, row, col, got, want, rel, 超容差倍数)，并按列号分组统计；judge 要求 json 存在、字段完整、元素数 ≥1，且给出「列号分布」结论（是否同列）。
1) 变体目录 /home/wzh/go/cannjudge/lstsq/work/W34-VP-705-c2-localize/code 存在，且 `diff -ruN /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code /home/wzh/go/cannjudge/lstsq/work/W34-VP-705-c2-localize/code` 只有 op_kernel/linalg_lstsq.cpp 一个文件改动（单变量，hunk 数与描述一致）；
2) 本地两 shape 均 [summary] PASS 且 bad_sol=0 bad_res=0：
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-705-c2-localize/code VP-705 --m=64 --n=16 --k=1 --batch=1 --cores=1
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-705-c2-localize/code VP-705 --m=64 --n=64 --k=8 --batch=1 --cores=1
3) python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-705-c2-localize/code → 规则1+2 = 0；
4) bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-705-c2-localize/code VP-705 --build-only → REAL_RC=0（真机编译门禁）；
5) result.json 写 submit_variant=W34-VP-705-c2-localize；diff.patch 落 evidence/；evidence/ 里必须贴本地两条命令的完整输出。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：40 分钟
