# VP-206 · c11 靶点定位（纯本地 f32 复刻，零额度）

1. **怎么测的**：只读 `work/W16-V70-normV`。官方 harness 只在 bad 时打印前 4 个解，故把 `local/cpu_sim/cpu_sim_main.cpp` 原样复制到 `/tmp` 并只加 `--dump=`（不改数值路径），用同一套 CANN tikicpulib 参数编译，dump `A/B/sol/res/ws/Xgold`；再用纯 C++ `replica.cpp` 按 kernel 顺序（`tsum_add` 补偿和、单位化 `v_hat` Householder、列主序右到左回代）复刻 f32，与 f64 参考（harness 同序 `HouseholderLstsq64`）逐元素分段对比。
2. **J1（复刻保真）**：8 个 shape 全部**逐位一致**——replica vs 仿真 `sol` bit_mismatch=0/256、0/256、0/512、0/512、0/800；QR 后的 `BT`（C）也 0 失配；f64 参考与 harness dump 的 `Xgold` 差 0.0。远优于 1e-6 门槛。
3. **J3（归因）**：8/8 shape 判 **QR 主导**。QR-only 隔离（f32 C/R → f64 回代）≈ e_x，而回代单独只有 2.9e-7~7.9e-7；ratio QR/BACKSUB = 84~1095。R 对角（回代除数）精度 9e-8~2.2e-7，归一化 R 非对角误差 1.7e-8~4.4e-8（原始 rel 出现 1e6 级是近零抵消伪影）。
4. **J2（靶点）**：主形状 n=64/m=128 argmax_i=52（n-1=63）、n=128/m=256 argmax_i=101（n-1=127），top-8 落在最后 4 行的 0/8，**无一在 n-1**；cond=100 下 hard_bad=0，soft(rel>1e-5)=5/12。
5. **c11-like 复现**：n=200,k=4,m=200（n·k=800，与 c11 实际 n·k 相同）+ cond=1e6 时出现 **3 个超容差元素**：i=115/c=3（lin=463, rel=1.261e-04）、i=120/c=2（482, 2.601e-04）、i=176/c=2（706, 2.735e-04）；argmax 不在 n-1=199，QR 主导 ratio=507。数量 3 与 c11 真机「2400 元素错 3 个」同形态。
6. **J5 判读**：分支 A（W17-04 命中靶点）不可达——回代段单独最多贡献 7.9e-7，two-float 补偿最多能消掉 2.7e-4 里的 ~0.3%；分支 B（靶点分散/误差在 QR）成立 ⇒ **VP-204 假设被本地模型否证，W17 应转 QR 段**（重正交 VP-205 / 列主元 VP-201 / 列均衡 VP-203）。
7. **坑 1**：官方 harness 不 dump 全量 sol，必须自建 driver；且必须用 `--dump` 之外零改动，否则复刻对照失去意义（本实例 `main_dump.cpp` 仅加落盘与 `--dump=` 解析）。
8. **坑 2**：x 量级跨 6 个数量级，必须同时看相对误差、绝对误差与平台容差 `1e-4+1e-4|x64|`；cond=1e6 时 i=199 的 abs=0.5 但 rel=5e-5 仍在容差内。cond 只改 A 不改 B（B 由同一 rng 状态生成，sha256 相同）。
9. **复现**：把 `evidence/*.sh|*.cpp|*.py` 放回 `/tmp/vm3-VP-206-dump/`，然后 `bash build_dump.sh` + `bash build_replica.sh` → `bash run_all.sh` → `bash run_cond.sh` → `bash run_c11like.sh` → `bash check_inputs.sh`（seed=20261017 逐位重建 A/B，sha256 全等）→ `python3 make_evidence.py`（生成 `inputs.json` 75,977B ≤200KB）。
10. **边界**：c11 真实数据未知；cond=1e6 是为诱发同形态失配的模型设定，index 是模型预测而非对隐藏 case 的断言；未用任何模型通道、未提交平台，`cost_tokens_est=0`。
