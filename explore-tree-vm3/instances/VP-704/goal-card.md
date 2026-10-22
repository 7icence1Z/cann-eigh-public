# 目标卡 · VP-704

- 假设：PR#49 致远队 pinv（f32 + Householder + tau，已 Pass）在 beta/v 归一化/w=tau·(v·c) 三处与 V712 存在实质写法差异；其中至少一处能解释 nk-1 的末位偏差
- 判据：

```
产出 evidence/pinv-diff.md，三段各给出 pinv 行号 + V712 行号 + 原文 + 判定（逐位同/语义等价/实质不同）；判据：三段全部有行号与判定，且至少给出 1 条可执行建议（若为实质不同，必须给出对应变体目录并满足公共判据 1-4；若三段全等价，verdict=INCONCLUSIVE 并列出 pinv 中其它所有可能影响末位的行号清单）。
1) 变体目录 /home/wzh/go/cannjudge/lstsq/work/W34-VP-704-pinv-diff/code 存在，且 `diff -ruN /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code /home/wzh/go/cannjudge/lstsq/work/W34-VP-704-pinv-diff/code` 只有 op_kernel/linalg_lstsq.cpp 一个文件改动（单变量，hunk 数与描述一致）；
2) 本地两 shape 均 [summary] PASS 且 bad_sol=0 bad_res=0：
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-704-pinv-diff/code VP-704 --m=64 --n=16 --k=1 --batch=1 --cores=1
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-704-pinv-diff/code VP-704 --m=64 --n=64 --k=8 --batch=1 --cores=1
3) python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-704-pinv-diff/code → 规则1+2 = 0；
4) bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-704-pinv-diff/code VP-704 --build-only → REAL_RC=0（真机编译门禁）；
5) result.json 写 submit_variant=W34-VP-704-pinv-diff；diff.patch 落 evidence/；evidence/ 里必须贴本地两条命令的完整输出。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：55 分钟
