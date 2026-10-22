# 目标卡 · VP-708

- 假设：V712 只清零了 ubSol；BT workspace 在 batch/多 case 复用时可能残留，使 nk-1 的第一项（BT[n-1]）偏一个末位；写前整段清零后 nk-1 应更接近 golden
- 判据：

```
除公共判据外：在 BT 第一次写入前（P3 TB 段之前）把 mWs 的 BT 区（mK 列 × mPa 全段）用零 buffer DataCopyPad 覆盖；diff 只新增该段（≤10 行）；另需 evidence/zero-diff.log 证明零值输入下输出不变。
1) 变体目录 /home/wzh/go/cannjudge/lstsq/work/W34-VP-708-bt-clear/code 存在，且 `diff -ruN /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code /home/wzh/go/cannjudge/lstsq/work/W34-VP-708-bt-clear/code` 只有 op_kernel/linalg_lstsq.cpp 一个文件改动（单变量，hunk 数与描述一致）；
2) 本地两 shape 均 [summary] PASS 且 bad_sol=0 bad_res=0：
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-708-bt-clear/code VP-708 --m=64 --n=16 --k=1 --batch=1 --cores=1
   bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-708-bt-clear/code VP-708 --m=64 --n=64 --k=8 --batch=1 --cores=1
3) python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-708-bt-clear/code → 规则1+2 = 0；
4) bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-708-bt-clear/code VP-708 --build-only → REAL_RC=0（真机编译门禁）；
5) result.json 写 submit_variant=W34-VP-708-bt-clear；diff.patch 落 evidence/；evidence/ 里必须贴本地两条命令的完整输出。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：45 分钟
