# VP-704 notes

怎么测的：只读比对 `pr-pinv/linalg_pinv.cpp`（4603 行）与 `W32-V712-nonzero-clear/code/op_kernel/linalg_lstsq.cpp`（480 行）的 Householder 三段，
抽原文写 `evidence/pinv-diff.md`；然后把 pinv 的经典 β 形式（β=2/(‖v‖²+1e-30)、v 不归一）移植进 V712 生成变体 `W34-VP-704-pinv-diff`，跑公共判据 1–4。

关键结论：pinv 的 `tau`（L2360/L2383）是 Cholesky 主元阈值，**不是** Householder tau；pinv 反射子全是 `β=2/(v·v)` 形式（L407/L443/L525/L661/L702）。
三段（β / v 归一化 / w 系数）判定「实质不同（浮点实现，数学等价）」，推导见 pinv-diff.md §4（β·v0² = τ）。

坑 1：首版移植把 pinv L390 的 `s2` 误当 tail-only 范数 —— pinv 的 `s2` 从 `t==kk` 起累加**含 x0²**（整列范数），漏掉后 shape1 直接 FAIL（bad_sol=15, sol_worst_rel=7.3e-02）；
改成 `float ss = a0*a0;` 起累加后恢复 PASS。**这是移植时最容易踩的一行。**

坑 2：`--build-only` 的 harness 不打印 REAL_RC，得用 `$?` 自己附加；编译产物 `/tmp/vm3-VP-704-build/app_cpu` 的 mtime 可佐证本次真实编译。

复现：
```
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-704-pinv-diff/code VP-704 --m=64 --n=16 --k=1 --batch=1 --cores=1
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-704-pinv-diff/code VP-704 --m=64 --n=64 --k=8 --batch=1 --cores=1
python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-704-pinv-diff/code
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-704-pinv-diff/code VP-704 --build-only; echo REAL_RC=$?
```
本地指标：shape1 基线 6.147e-07 → 变体 1.262e-06；shape2 基线 2.978e-04 → 变体 1.974e-04（均 bad_sol=0/bad_res=0）。
即：移植**没让本地指标变差（同量级）**，但本地 harness 判不出 nk-1 是否逐位对齐 —— 该点只能由平台真机判据回答。
