# VP-611 · eigh n=50 补 ISCALE/DLASCL（验证 ISCALE 是否为 2% 反号主因）

- 测法：以 `submit/code`（当前基线 md5=936c99bc；任务书写的 safe128 已过期）为底，在 `M1DDsteqr` 加 dsteqr.f L264–284 正向 + L513–528 回缩放（+41 行/-0 行）；用 run.sh 同款参数 + `instantiate.cpp` 的 `-DEIGH_KERNEL_PATH` 构建 base / v1(LAPACK 原样 double 常量) / v2(f32 域适配) 三 app；`sim_main.cpp` 复制到 /tmp 加 `diagwide`(λ=logspace(-6,6)) / `uniscale`(SIM_U_SCALE)；n=50 b=3 uplo=0，5 配置×3 seed×batch3。
- 结论 FAIL：v1 与 base **逐位相同**（double 阈值 SSFMIN=3.0e-123/SSFMAX=2.2e153 与 f32-hi 域 1.4e-45..3.4e38 无交集=死代码）；v2 仅在 diagwide 叶子块触发 5 次 ISCALE=2，反号 57/450→57/450、pr_V 0.516622 不变；pairs/uniscale 0→0。
- 坑1：dstedc 路径 `M1DSolve2`（L2761–2770）在 dlaed0/dsteqr 前已把 D/E 归一到 `max(|D|,|E|)` ⇒ dsteqr 内 ANORM≤1，几乎不触发缩放。
- 坑2：不能用 kernel 的 `EPS_F=2^-53` 算 SSFMIN（得 8.8e12 会把正常矩阵全部误缩放）；f32 域必须 EPS=2^-23、SAFMIN=FLT_MIN。
- 坑3：nearmerge / uniscale 1e20 基线全 NaN（本地仿真崩溃）不能作判据；diagwide 反号列 100% 在小 |λ| 列（λ 相对误差 4e3–6e3，f32 输入丢小特征值）。
- 坑4：sim 输出 float(%.9g) 看不出是否触发 ISCALE，需 instrumented 变体 printf 计数（evidence/j4_instrument_trigger.log）。
- 复现：`evidence/j2_make_variant.py` → `evidence/j3_build_app.sh <kernel> <out> <kinc>` → `PYTHONPATH=/home/wzh/go/pylibs /usr/bin/python3 evidence/j3_scan_v611.py out.jsonl 1,2,3 <app>:<label>`。
- 纪律：未替换 submit/code（md5 前后一致）、未改 sim_main.cpp、未调平台接口；变体 4 文件齐全但不建议提交（pr 无收益）。
