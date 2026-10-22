# VP-613 · eigh n=256 双守卫拆除（w25-e8-n256-guard）

1. **核算**：任务书里的 `ubFloats 271424B` 是**旧式虚报**——n=256 时公式 `n²+8n+n+8+8=67856 floats=271424B`（Q 已移 GM 却仍按 n² 计）。W24-V608 代码基按实际 `InitBuffer` 核算：n=256/R=32 只有 173824B ≤ 188416B。所以「越界」那一半守卫已不成立。
2. **真正的三重闸门**（必须同时放开才「能进」）：kernel `if (n > 200) return`（2904）+ `else if (n <= 200)` GM 分支（3084）+ host `needGmWs = n>50 && n<=200`（62）。改到 n≤256，保留 n>256 return。
3. **变体**：`eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V613-n256tile/`（4 文件 + build.sh），底 = W24-V608-nlargen（largen-256 的 n>128 分块演进版；largen-256 的 n>200 会落 Jacobi 整块 UB 回退，不能承接 n=256）。改动：aRows 32→48（R=48）、iFloats 档位到 256、blkRows 封顶 48、守卫 n>256、分支 n≤256、wsSlots/perCore 改实际 GM 布局 `13n²+24n+208`。`bash build.sh` 语法编译 kernel/host 双 rc=0。
4. **坑**：本地 CPU 仿真 n=8 通过（crit1/2/4 PASS、crit3 1.36 FAIL 属 harness Q 布局口径），n=64/192 一律 SIGSEGV。静态核算解释主因：旧 `wsSlots=8n²+16n+256` 对任意 n>50 都短 62%（n=192 需 520912 槽 vs 298240），再加上 ZBT 的 float/slot 混用（见第 7 条）⇒ 实需 `14n²+24n+208`。已改并重编，n=192 仍崩；n=64 崩因未定位（3143-3144 已传真实 SC1/SC2，故不是 `vSa[26]` 栈溢出）。
5. **复现**：`bash <变体>/build.sh`；本地仿真 `bash evidence/j3-local-sim-run.sh --n=192 --batch=1 --cores=1`（harness 副本在 /tmp/vm3-VP-613-sim，已适配 W24 tiling 结构与 GM workspace 大小）。
6. **判 INCONCLUSIVE**：J1/J2 闭合、J3 只有编译证据；n=192/256 的数值一致性既无本地成功运行也无真机，故不给 PASS。不是 NO_RESULT。
7. **补记（explore 只读调查）**：GM 布局唯一越界点是 `ZBT = QB + n²` 被当**槽**下标用（`TransposeGm gm[2*(ZBT+…)]` 2545、`M1DBacktransformGm t.gm+2*ZB` 2561），而 qGm 是 float 偏移 ⇒ 实需 `14n²+24n+208` 槽（旧 8n² 短 62%，13n² 还差 n²）。变体已改 14n² 并重编 rc=0，n=192 仍 SIGSEGV，崩点未定位。
