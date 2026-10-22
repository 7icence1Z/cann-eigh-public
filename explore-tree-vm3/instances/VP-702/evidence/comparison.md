# VP-702 三组对照（cpu_sim，cond=100，seed 默认，mode=aiv，cores=1）

| 变体 | shape | sol_worst_rel | sol margin | bad_sol | res_worst_rel | res margin | bad_res | verdict |
|---|---|---|---|---|---|---|---|---|
| W34-VP-702（只去 tsum_add） | 64x16 k=1 | 2.468e-06 | 0.007 | 0 | 5.965e-08 | 0.001 | 0 | PASS |
| W34-VP-702（只去 tsum_add） | 64x64 k=8 | 1.851e-04 | 0.101 | 0 | 0.000e+00 | 0.000 | 0 | PASS |
| W34-VP-701（全去 two-float） | 64x16 k=1 | 2.468e-06 | 0.007 | 0 | 5.965e-08 | 0.001 | 0 | PASS |
| W34-VP-701（全去 two-float） | 64x64 k=8 | 1.851e-04 | 0.101 | 0 | 0.000e+00 | 0.000 | 0 | PASS |
| W32-V712（基线，保留 two-float） | 64x16 k=1 | 6.147e-07 | 0.005 | 0 | 2.263e-08 | 0.000 | 0 | PASS |
| W32-V712（基线，保留 two-float） | 64x64 k=8 | 2.978e-04 | 0.207 | 0 | 0.000e+00 | 0.000 | 0 | PASS |

margin = max(err/limit)，limit = 1e-4 + 1e-4*|golden|（cpu_sim_main.cpp:285/297），越小越好。

结论：
1. VP-702 与 VP-701 在两个 shape 上 `[result]` 行逐字节相同（除 wall_ms）⇒ 只去加法补偿与全去 two-float 不可区分。
   原因：tsum_mul 的乘法残差 e 存在 comp 里，最终靠 `sqrt(ss+ssC)` / `w = tau*(w+wC)` / `ubV.SetValue(0, ss+ssC)`
   的 f32 加法回加，e ≪ ulp(ss) ⇒ 被完全舍去，Dekker TwoProduct 在这条 lstsq 累加路径上无效。
2. 相对基线：shape1 误差 ×4.0（margin 0.005→0.007，仍为容限的 1/140），shape2 误差 ×0.62（margin 0.207→0.101，改善 ~2x）。
3. 本地 golden 是主机 fp64 Householder QR（cpu_sim_main.cpp:7），不是"纯 f32 golden"；
   因此"是否让 nk-1 命中平台 f32 golden"无法在本地判定，需平台回测（本变体已备好可提交）。
