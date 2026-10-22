# VP-502 · g02-lastslot-decomp（nk-1 误差分解）笔记

- 怎么测的：写了纯 C++ 的 f32 逐位复刻器 `evidence/sim_qr.cpp`（kernel L175-255 的 Householder QR +
  `tsum_add` TwoSum + L259-283 回代，`-ffp-contract=off` 保证每步 round 到 binary32），用 4 个精度开关
  （R 对角 / C / 除法 / + 3 个附加）跑 6 shape × 3 seed = 18 case，指标是 nk-1 相对误差 + 与 f64 参照的逐位匹配数。
- 结论：R 对角 f64 化只降 0.7%（0.19x–4.91x，4/6 shape 更差），最后 pivot 单独 f64 为 0.0%，除法 f64 逐位相同；
  C 分子占预算 96.0% ⇒ 假设被证伪，最小改动方向是反射器/列更新的累加精度（f64 累加 + f32 存储，上限 96.6%）。
- 坑 1：环境没有 numpy，`local/ref/*.npz` 用纯标准库（`zipfile` + `.npy` 头解析）解，脚本是 `evidence/npz2bin.py`；
  npz 里 key 叫 `solution` 不是 `sol`，且是 3 维（batch 维取 slice 0）。
- 坑 2：变体 b 在部分 case 会「改善为负」——因为 R 对角改为 f64 后存回 f32 只动最后 1 ulp，方向随机；
  别把单 case 的 2.09x 当收益，要看 18 case 的中位数（1.27x）与均值改善（0.7%）。
- 坑 3：变体 f（R 侧全 f64）同时让反射器变准，所以它的 96.6% 不能读成「R 对角重要」；配合变体 c 的 6.2%
  才能定位到「v 由 f32 列更新污染，再投影出 C」。
- 复现：`cd instances/VP-502/evidence && g++ -O2 -std=c++17 -ffp-contract=off -fno-fast-math -Wall -Wextra sim_qr.cpp -o /tmp/w23/vp502/sim_qr && /tmp/w23/vp502/sim_qr /tmp/w23/vp502/decomp_table.json && python3 per_shape.py /tmp/w23/vp502/decomp_table.json`（1.3 s）。
- 语义对拍：`/tmp/w23/vp502/sim_qr --validate /tmp/w23/vp502/G2a.bin` 的 f64 路径与 numpy gels golden 差 2.5e-12。
