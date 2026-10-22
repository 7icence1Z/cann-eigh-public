# VP-701 · A1 全部去 two-float（W34）

1. 变体：`cp -r W32-V712-nonzero-clear/code W34-VP-701-de-2f-all/code`，只用 `evidence/patch_de2f_all.py`（锚点 `assert count==1`）改 `op_kernel/linalg_lstsq.cpp` 的 `tsum_add`/`tsum_mul` 两函数体，其余（dlapy2/列均衡/tau/Axpy/回代/residuals，以及 tsum_mul 上方那段 Dekker 注释）一字未动 —— 所以注释已与实现不符，是单变量纪律的代价，后续统一清理。
2. 判据1：`diff -ruN <base> <var>` → 1 文件 2 hunk（`@@ -16,10 +16,8 @@`、`@@ -28,17 +26,8 @@`），落 `evidence/diff.patch`；`grep -vE '^\s*//' | grep -nE 'TwoSum|Dekker|...'` 空。
3. 判据2：`build_variant.sh <var> VP-701 --m=64 --n=16 --k=1 --batch=1 --cores=1` 与 `--m=64 --n=64 --k=8 --batch=1 --cores=1` 均 `[summary] PASS`，bad_sol=0 bad_res=0（完整输出在 `evidence/judge2_run_*.log`）。坑：`build_variant.sh` 产物固定在 `/tmp/vm3-VP-701-build`，换变体要留意增量重编；对照基线时我换了 VP 名（`VP-701-baseline`）避免互踩。
4. 判据3/4：`compliance_check.py <var>` → r1=0 r2=0 r3=0；`--build-only` → `REAL_RC=0`（`$?` 要自己 echo，脚本本身不打印 REAL_RC）。
5. 对照读数（非判据）：W712 基线 shape1 sol 6.147e-07 / shape2 2.978e-04；去 two-float 后 shape1 变差 4.0x、shape2 变好 1.6x，方向相反 ⇒ 本地 cpu_sim golden 分辨不出 nk-1 是否与真机 scipy sgels golden 逐位相等，崩组恢复须真机。
6. 复现（一条龙）：`python3 instances/VP-701/evidence/patch_de2f_all.py <var>` → 两 shape `build_variant.sh` → `compliance_check.py` → `build_variant.sh --build-only; echo REAL_RC=$?`。
