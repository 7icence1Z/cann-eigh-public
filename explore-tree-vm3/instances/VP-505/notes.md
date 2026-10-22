# VP-505 notes（g05-probe-design · 零额度 · 未提交）
- **测法**：`cp -r` V228 → `work/W23-V505-probe-{half,double}`，只改 `op_kernel/linalg_lstsq.cpp:337` 一行（`ubSol[nk-1] ← 原值×0.5f / ×2.0f`；原值就在 `ubSol[nk-1]`，回代+反缩放已写好，直接 GetValue）。
- **验收**：`tools/build_variant.sh <dir> VP-505 --build-only` rc=0 ×2；用 /tmp 里打了 `--dump` 补丁的 `cpu_sim_main.cpp`（项目树只读）跑 `128×64×4 b1` 与 `64×32×3 b2`，逐元素比对 solution 255/256、191/192 逐位一致、只有 `idx=n*k-1` 差；`P2/P1=4.0`，`P1=0.5×o`/`P2=2×o` bit 精确（对照 local-only「不置零」天然值变体，仅存 /tmp）。
- **坑 1**：改点在 `if (b+1u == mBatch)` 内，只有**最后一个 batch** 的 nk-1 被改（batch=2 已验）。
- **坑 2**：`residuals` 由 `ubSol` 算（`line 366`），改 nk-1 必然连带改**最后 batch 的 `residual[k-1]`**（margin：V228 245.9 → P1 91.9 → P2 2.33）。solution 侧只有 1 元素变；该耦合已在判读表 §3 建模（`Δ=±2/−1` 即说明分子含 residuals）。
- **坑 3**：写工具被限制在实例目录，`work/` 变体只能用 bash+python3 精确替换，并 `diff -u` 复核为 1 行。
- **复现**：`bash instances/VP-505/evidence/repro.sh > sim.log 2>&1`（全本地，产物落 `/tmp/vm3-VP-505-*`）。
- **判读**：`evidence/verdict_table.md`（三分支 / P1×P2 联合 / c2 dirty 规则 / 门禁 `pr=0` 附加支）。
- **提交**：`evidence/submit_cmds.md`（enqueue+worker 唯一写者；gate 直连仅备案），本实例一次都没执行。
