# VP-601 · X1 · nk-1 位掩码 finite 守卫（W33）

- **怎么测的**：基线 `cannjudge/lstsq/work/W32-V712-nonzero-clear/code`（只读）→ 复制到 `/tmp/vm3-VP-601-variant/code`；在 `SolveOne` 里回代写满 `ubSol` 之后（`(void)b;` 后）、`DataCopyPad(mSolGm[solBase], ubSol, cpS)` 之前，插入 13 行位掩码守卫：`(bits & 0x7F800000U) == 0x7F800000U` 即 NaN/Inf ⇒ 该元素置 `0f`。`tsum_mul`(Dekker)、回代除零守卫、`invS` 下限全部未动。
- **判据结果**：两 shape CPU sim 均 PASS（64x16x1 sol_worst_rel=6.147e-07；64x64x8 2.978e-04，bad_sol=0/bad_res=0）；位掩码形式在 line 418，全文无 `x != x`（3 处 `!=` 都是与 `0.0f` 比较的除零守卫）；compliance 规则 1+2 = 0；diff 仅 1 文件 1 hunk。
- **有限值不变的硬证据**：把 `local/cpu_sim` 拷到 `/tmp/vm3-VP-601-harness` 并加 `--dump=<path>`（补丁见 evidence，共享 harness 未改），基线与变体各跑两 shape，dump 的 solution+residuals **逐位一致**（shapeA md5 `074e1e7c…`、shapeB `93a2605a…`）。
- **坑 1（最重要）**：本地 harness 对 NaN **免疫**——判定式 `err > lim` 在 `got=NaN` 时恒 false，所以「无守卫 + 注入 NaN」也会报 PASS。因此本地只能证明守卫行为，**不能证明**「平台见 NaN/Inf 判整 case 0」。
- **坑 2**：注释里原来写了 `x!=x` 字面，会被「全文无 x!=x」这条机检误伤，已成「float 与自身自比较」改写。
- **注入自测（守卫非空转）**：`ubSol[nk-1]=NaN` 后，带守卫 `sol[15]=0.0`、`res[0]=11.594574`（全有限）；无守卫 `sol[15]=nan`、`res[0]=nan` —— 证实 residuals 阶段读 `ubSol`，NaN 会扩散到整列，与「整 case 0」谱系机制一致。
- **产物**：变体落 `cannjudge/lstsq/work/W33-VP601-finite-mask/code`（sha256 见 evidence/work-variant-sha256.txt），`submit_variant=W33-VP601-finite-mask`；未做任何平台提交。

复现：
```bash
cd /home/wzh/go/cannjudge/lstsq/local/cpu_sim
LSTSQ_KERNEL_SRC=/home/wzh/go/cannjudge/lstsq/work/W33-VP601-finite-mask/code/op_kernel/linalg_lstsq.cpp \
LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-601-sim bash build_and_run_lstsq.sh --m=64 --n=64 --k=8
python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W33-VP601-finite-mask/code
diff -ruN /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code /home/wzh/go/cannjudge/lstsq/work/W33-VP601-finite-mask/code
```
