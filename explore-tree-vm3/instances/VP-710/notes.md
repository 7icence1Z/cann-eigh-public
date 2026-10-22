# VP-710 · B7 djj 极小守卫（|djj| > 1e-15f）实测笔记

- 变体：`/home/wzh/go/cannjudge/lstsq/work/W34-VP-710-djj-floor/code`，基线 `W32-V712-nonzero-clear`，只改 `op_kernel/linalg_lstsq.cpp:393-395`（+2/-1，1 hunk）：`djj != 0.0f` → `ad=|djj|; ad > 1e-15f`。392 注释未动（控 diff）。
- 判据 2/4：`build_variant.sh` 两条 shape 均 `[summary] PASS` 且 `bad_sol=0 bad_res=0`（64x16 sol 6.147e-07 / res 2.263e-08；64x64 sol 2.978e-04 margin 0.207）；`--build-only` REAL_RC=0；合规规则1+2=0。
- 注入测试的坑：harness 没有「QR 之后、回代之前改 workspace」的钩子，所以在 `/tmp/vm3-VP-710-inject/{base,var}` 两份 kernel 副本里、`djj` 读出处强制 `jj==mN-1 → djj=1e-20f`（等价地让 R 末对角为 1e-20），注入代码两版逐字相同，仅保留各自守卫。读数：基线 `xj=2.861637e+19`（bad_sol=16），变体 `xj=0.000000e+00`（bad_sol=1）。
- 无回归对照：未注入的基线 64x16 与变体 64x16 四项指标完全一致（6.147e-07 / 2.263e-08 / 0 / 0）⇒ 守卫在正常 case 不触发。
- 结论含义：守卫能阻断 xj 爆炸（NaN/Inf 源），但注入病态末对角后仍有 1 个 bad_sol，说明它不修复精度路径；与 W23 g02（除法 0% 误差预算）一致，别指望它改 nk-1。
- 复现：见 `evidence/diff.patch`、`run-64x16.log`、`run-64x64.log`、`build-only.log`、`compliance.log`、`djj-inject.log`；注入副本留在 `/tmp/vm3-VP-710-inject/`。
- 轨迹：变体 `code/` 之外未改任何共享配置/yaml；回滚 = 删 `work/W34-VP-710-djj-floor` 即可。
