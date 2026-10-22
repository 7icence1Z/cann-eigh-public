# VP-305 · n05-pivot-static 记录

- 方法：`evidence/pivot_static.cpp` 自带生成器（MakeMatrix 同算法 + 列缩放/置换，seed=20261019）；f32 复刻 VP-206 `ReplicateKernel`，加两条 pivoting 分支：`pivot_v73`（照抄 W17-V73）与 `pivot_correct`（同选列规则 + LAPACK 式 perm）；f64 同算法参考，`x_gold`=f64 nopivot。
- 三组：g0 列范数严格递增 1e-3..1e3（cond 1e6）、g1 随机列缩放 1e-6..1e6（log-uniform，cond 8.77e11）、g2 MakeMatrix cond=1e8 + 列置换；f32 矩阵落 `evidence/matrices/<gid>/{A,B}.f32`。
- 结果：nswap=32/56/59（真触发）；C[n-1][k-1] 相对变化 4.456x/2.984x/1.384x（**改变成立**）；该元素相对误差 1.86e-7→5.32e-7、1.08e-7→2.94e-7、1.05e-7→1.65e-6，改善倍数 0.350x/0.366x/0.064x（**未降低，反而恶化 2.7–15.8x**）。
- **坑（P0）**：V73 的 `perm[j]=pj`（源码唯一写入点 `linalg_lstsq.cpp:209`）不追踪原始列号，nswap>0 时 perm 非置换（dup_slots=32/33/30；g0 头尾镜像 `63..56 | 56..63`），反置换后解全错（sol_worst_rel 6.7e6/1.3e13/1.9e8，bad_sol 256/190/188）。修正 perm 后 sol_worst_rel=4.375e-4/2.209e-4/1.254e-4（相对 nopivot 0.952x/0.211x/0.404x，仍无改善）；`x[n-1][*]` 行误差 2/3 组改善（1.25x/0.40x/3.46x），但全局最坏值不改善。
- 复刻可信度：g0 dump 成 VP-206 兼容目录后跑 `../VP-206/evidence/replica.cpp`，`replica_vs_sim bit_mismatch=0/256`、`BT bit_mismatch=0/256`（`evidence/replica206_crosscheck.log`）。
- 复现：`g++ -std=c++17 -O2 -ffp-contract=off -fno-fast-math -o /tmp/pivot_static pivot_static.cpp`；`/tmp/pivot_static --m=128 --n=64 --k=4 --seed=20261019 --matdir=matrices --jsonout=pivot_static.json`；对拍：`g++ -O2 -o /tmp/replica206 ../VP-206/evidence/replica.cpp && /tmp/replica206 --dir=/tmp/vm3-VP-305-dump-g0 --m=128 --n=64 --k=4`。
- 判读：pivoting 改变 C 最后一列但不降低其误差；V73 实现另有 perm bug；**W19 建议 0 发**（省下那 1 发）。
