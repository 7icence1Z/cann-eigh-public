# 目标卡 · VP-709

- 假设：LAPACK sgels 是「sgeqrf 存 v/tau → sormqr 统一应用 Qᵀ 到 B」两段式；V712 是「边分解边更新 B」，w 的累加次序与 golden 不同，nk-1 因此差末位；改两段式后应逐位命中
- 判据：

```
除公共判据外：把 3b 段（B 的全部列更新）从 j 循环内移出，改为 j 循环结束后的独立 pass；需要把每个 j 的 v 与 tau 存到 workspace（新增 per-j 的 v 存储）；diff 只涉及 kernel 且结构改动有注释说明；本地两 shape PASS；另加 m=128 n=64 k=8 PASS。
1) 变体目录 /home/wzh/go/cannjudge/lstsq/work/W34-VP-709-sormqr-two-phase/code 存在，且 `diff -ruN /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code /home/wzh/go/cannjudge/lstsq/work/W34-VP-709-sormqr-two-phase/code` 只有 op_kernel/linalg_lstsq.cpp 一个文件改动（单变量，hunk 数与描述一致）；
2) 本地两 shape 均 [summary] PASS 且 bad_sol=0 bad_res=0：
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-709-sormqr-two-phase/code VP-709 --m=64 --n=16 --k=1 --batch=1 --cores=1
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-709-sormqr-two-phase/code VP-709 --m=64 --n=64 --k=8 --batch=1 --cores=1
3) python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-709-sormqr-two-phase/code → 规则1+2 = 0；
4) bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-709-sormqr-two-phase/code VP-709 --build-only → REAL_RC=0（真机编译门禁）；
5) result.json 写 submit_variant=W34-VP-709-sormqr-two-phase；diff.patch 落 evidence/；evidence/ 里必须贴本地两条命令的完整输出。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：70 分钟
