# VP-601 · L1 sgeqp3 列主元 QR 完整复刻（W24）

**怎么测**：本地无 LAPACK 源码/库、无 numpy（见 `evidence/reference_lookup.log`），故按 LAPACK 3.x 公开标准算法手写 f32 逐步模拟器 `evidence/sgeqp3_sim.cpp`：K0=V228 kernel 顺序（列 inf-范数缩放 + TwoSum 补偿 Householder + 反缩放 + 末位置 0）、K0raw=同序不置 0、K1=SGEQP3（Businger-Golub 列主元 vn1/vn2 + SLARFG/SLARF + SORMQR + STRSM + 逆 perm）、K1s=K1+保留 V228 列缩放。数据生成完全复用 `local/cpu_sim/cpu_sim_main.cpp` 的 Lcg + MakeMatrix，先量化到 f32。

**结果**：36 组（6 shape × seed{1,20261017,42} × {原序,列乱序}）里 sgeqp3 对 nk-1 的相对扰动中位 1.06e-6、上界 2.04e-3；35/36 组 <1e-4，仍落真机实测的「原值±1e-4 整 case 0」区 ⇒ 比 V228 置 0 的 total-1 更差。原序数据上 nswap 恒 0（18/18），列乱序后 nswap 10~764 但 nk-1 差仍 6.5e-8~1.3e-5。K1s 在大档仍失 1~9 个非 nk-1 元素。improved_cases=0 → FAIL，不出 patch。

**坑**：① 平台 golden 本地不可得，`local/ref/*.npz` 是本地 numpy 生成的 f64 数据、不是平台 testcase；② `MakeMatrix` 造出的 A 列范数天然降序 ⇒ 不加 `--permute` 时 sgeqp3 的主元分支从不执行，单看原序会误判「sgeqp3 完全无效」；③ K0 必须与真机 kernel 逐位对拍后才可用（否则差异统计会把模拟器偏差记在 sgeqp3 头上）。

**复现**：
```
g++ -O2 -std=c++17 evidence/sgeqp3_sim.cpp -o /tmp/vm3-VP-601-sgeqp3-sim
/tmp/vm3-VP-601-sgeqp3-sim --cond=1000 --json=full_c1e3.json
/tmp/vm3-VP-601-sgeqp3-sim --cond=1000 --permute --json=perm_c1e3.json
python3 evidence/summarize_match_table.py full_c1e3.json perm_c1e3.json match_table.json
```

**坐标**：变体/证据 `work/W24-V601-sgeqp3/`（sgeqp3_sim.cpp、full_c1e3.json、perm_c1e3.json、match_table.json、k0_vs_kernel_parity.log）；实例 `verimode3/instances/VP-601/`；零平台额度。
