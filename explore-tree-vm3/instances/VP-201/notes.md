# VP-201 · V73-colpivot 记录

- 底：`cp -a work/W16-V70-normV/code work/W17-V73-colpivot/code`；只改 `op_kernel/linalg_lstsq.cpp`。
- 实现：QR 每步在剩余列 `[j,n)` 中按 `[j,m)` 平方和（tsum_add 补偿）选最大者；`pj!=j` 时整列交换
  AT(:,j)↔AT(:,pj)（ubC 作第二缓冲，两读两写）；perm 存 tPerm；回代后 `x[perm[j]]=x_perm[j]` 反置换。
  另加 κ(R) 对角比 + nswap 的 PRINTF（J4/J5 要求的诊断输出）。
- 构建/运行：`bash tools/build_variant.sh <dir> VP-201 [--build-only|--m=.. --n=.. --k=.. --batch=.. --cores=..]`。
- 结果：J1 只命中 linalg_lstsq.cpp；J2 rc=0；J3 bad_sol=0/bad_res=0；J4 128x64=3.199e-04、
  256x128=2.021e-04，与 V70 同形状逐位相同（零改善）⇒ FAIL。
- 口径核对：8.238e-06 是 V70 在 32x16/batch=1 的实测值（V73 同形状同为 8.238e-06）。
- 坑 1：pivoting 恒选 pj=j（nswap=0，cond=100 与 1e6 都如此）——harness 的 `MakeMatrix`
  `A=(Q1·diag(s))·Q2^T` 让列范数单调递减，xGEQP3 式列主元天然退化为恒等；κ(R) 对角比≈100。
- 坑 3：`bash` 工具里 `time` 前缀/后台形态会被判"dynamic command"拒绝，直接单条前台命令即可。
- 复现：日志见 `instances/VP-201/evidence/`，汇总 `summary.txt`，diff `19_j1_diff.patch`/`20_vs_v70_diff.patch`。
