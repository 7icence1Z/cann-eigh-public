# VP-203 notes（V76-colscale 列均衡）

1. 复制 `work/W16-V70-normV/code` → `work/W17-V76-colscale/code`，只改 `op_kernel/linalg_lstsq.cpp`：0) 扫 A 每列 `max|A_ij|` 到新增 `ubS`（n<=256）；1b) 按列把 AT 乘 `1/max(s_j,1e-30f)`（AT0 保持原始，残差用）；回代写解时乘回 `1/s_j`，并加 `R_jj==0` 除零守卫。
2. 构建/运行一律走 `tools/build_variant.sh`（内部 sed 4 个硬编码路径 → `/tmp/vm3-VP-203-*`），产物全部落 `/tmp`。
3. 坑：pass 1b 在 QR 段之前，不能用 QR 段才定义的 `cpCol`（首版编译错误），单独声明 `cpColSc`；`diff -rq` 确认改动只命中 kernel 一个文件。
4. κ(R) 用 `/tmp/vm3-VP-203-kappa.cpp` 离线算（复刻 harness 的 Lcg/MakeMatrix，A 先量化 f32）：缩放坐标的 `κ1(R)` 100 → 1.5129 (32x16) / 1.5812 (128x64)；换回原坐标 `R_a*D` 的对角比仍 ≈100。
5. 精度（batch=1）：32x16 `7.769e-06` vs V70 `8.238e-06`；128x64 `1.026e-04` vs V70 `3.199e-04`（3.12x）。b4 32x16：bad_sol=0 bad_res=0。
6. J5 全零列注入：复制 harness 的 `cpu_sim_main.cpp` 到 `/tmp` 加注入与 NaN 探针（不改项目树）→ 变体 `nonfinite_sol_res=0`，V70 基线同注入 `nonfinite_sol_res=32`、`sol_worst_rel=inf`。
7. J6 需平台 c11/c0/c1/c6/c8 的 pr（只有 V70 基线值，无 V76 的 after），本实例禁止提交 ⇒ INCONCLUSIVE，不做猜测。
8. 复现：`bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W17-V76-colscale/code VP-203 --m=32 --n=16 --k=4 --batch=4 --cores=4`；`... --m=128 --n=64 --k=4 --batch=1 --cores=1`；`g++ -O2 -o /tmp/vm3-VP-203-kappa /tmp/vm3-VP-203-kappa.cpp && /tmp/vm3-VP-203-kappa --m=128 --n=64`。
