# VP-503 notes（g03-lapack-order）

1. **怎么测**：单文件 C++ 同时实现 K0（当前 kernel：tsum_add 补偿 + 单位化 v_hat + w=2(v̂ᵀx)）、
   K1（LAPACK：plain f32 sdot、dlarfg `beta=-sign·‖·‖`/`tau=(beta-a0)/beta`、v 不单位化、saxpy 逐列）、
   G1（f64 Jacobi SVD）、G2（f64 Householder QR）、G3（f32 朴素 QR，独立代码路径）；
   6 组 shape（n*k*b=64/512/3072/45/300/2400）× 4 seed × cond∈{1e3,100,10}，共 164 数据集 / 25572 元素。
2. **关键坑 1**：本机无 numpy（`ModuleNotFoundError`），golden 全部用 C++ 的 f64 自实现，不要照抄 numpy 方案。
3. **关键坑 2**：必须 `-ffp-contract=off -fno-fast-math`，否则 x86 FMA 会把 sdot/saxpy 融合，破坏「顺序」对比。
4. **关键坑 3**：V70 kernel 的回代本就是 dtrsv/dtrsm 的右到左列更新形式，与 LAPACK 一致；真正改的只有 QR 段。
5. **结果**：K1 使 nk-1 误差**上升**（对 G1/G2：rel mean 1.003e-04→4.090e-04，失配元素 2666→7492）；
   仅对 G3（K1 的孪生）为 0，属构造性，不构成证据。死因：**去补偿**（消融 V1 单独就把 rel 抬到 3.81e-04），
   dlarfg tau/v 形式几乎中性（V2：1.012e-04）。
6. **旁证**：K0 对 G3 在 cond=1e3 下 30% 元素超容差 —— 若 golden 真是朴素 f32，平台 c2 应错 ~800 个而非 29 个。
7. **复现**：`g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math evidence/lapack_order.cpp -o /tmp/vm3-VP-503-lapack-order/lapack_order`
   → `./lapack_order --out=raw_cond1e3.json --cond=1e3 1 20261017 42 7` → `python3 evidence/analyze.py ... cond1e3`
   → `python3 evidence/analyze_ablation.py ...ablation.json cond1e3` → `python3 evidence/make_patch.py`。
8. **VP-501 未就绪**：`instances/VP-501/` 无 result.json/evidence，G1/G2/G3 由本实例按 VP-501 判据定义复刻（已在 report.md §0 标注）。
