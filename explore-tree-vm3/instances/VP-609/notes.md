# VP-609 · W33 对照基准：全标量 + 全双字（无向量点积路径）

1. **怎么测的**：复制基线 `cannjudge/lstsq/work/W32-V712-nonzero-clear/code/` → `/tmp/vm3-VP-609-src/code/`（不改 baseline / 不改 `submit/code`，md5 校验见 result.evidence），
   把 L310 `if (mA >= 64u && mA < 256u) { Mul + 尾部清零 + ReduceSum }` 整块删除，与 else 分支合并为 two-float 标量点积 `tsum_mul`（Dekker TwoProduct + TwoSum），
   并连带删掉仅供向量点积用的 `tMul/tRed/tWork` 三个 UB 缓冲与 `SolveOne` 的三个形参 ⇒ 源码中 `AscendC::Mul` / `ReduceSum` 各 0 次出现（`grep -rn` rc=1）。
2. **编译**：`LSTSQ_KERNEL_SRC=/tmp/vm3-VP-609-src/code/op_kernel/linalg_lstsq.cpp LSTSQ_CPU_SIM_OUT=... bash local/cpu_sim/build_and_run_lstsq.sh --build-only` ⇒ rc=0。
3. **本地两 shape**（`local/cpu_sim`，golden=f64 Householder QR，atol=rtol=1e-4）：m=64 n=64 k=2 与 m=256 n=256 k=4 均 `bad_sol=0 bad_res=0 => PASS`，
   无 nk-1 假阳性（本次未出现 facts 记的 `bad_sol=1`）⇒ 判据 1 满足。
4. **判据 3 不符**：本地仿真 wall_ms 变体/基线 = m=64 `6167.5/11494.1`（**-46.3%**）、m=256 `105469.2/106006.3`（-0.5%）；
   真机唯一可用先验是 W27-VP-652 的 **555,140 / 403,970µs = +37.4%** ⇒ 与判据字面「+100%~200%」差一个量级，故判据 3 判 FAIL、整体 FAIL（判据 1/2 满足）。
5. **坑 1**：删除 `if` 块时连带删掉了 `float w = 0.0f;` 那句，编译报 `'w' was not declared`（`AscendC::Axpy(ubC,ubV,-w,...)` 仍在用 w）；补回块外声明即可。
6. **坑 2**：cpu_sim 的 wall_ms 是 **-O0 功能仿真主机时间**，与真机 wall 无关（本例甚至反向：仿真里向量 API 有 per-op 开销，全标量更快）⇒ 只能做同 harness 相对比较，不能当判据 3 的真机读数。
7. **自洽校验**：m=256（mA≥256）在基线本来就走 else 标量分支，两版该段代码逐字相同，实测 `sol_worst_rel=9.903e-03 / margin=0.234` 完全一致 ⇒ 变体只在 mA∈[64,256) 改了路径。
8. **范围说明**：本变体的「无向量」指点积路径；`AscendC::Axpy`（W24-V603 rank-1 更新）与 `Duplicate`（ubSol 清零）仍保留，判据只点名 Mul/ReduceSum。
9. **复现**：见 result.json 的 `evidence` 命令；变体源码 `/tmp/vm3-VP-609-src/code/`，日志 `instances/VP-609/evidence/`。
