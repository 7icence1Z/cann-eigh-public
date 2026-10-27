> 当前最优已升至W279平台10/12，见../best-submit-10of12/；本目录源码仍为W245历史回退，未覆盖。

# best-submit-8of12：W245 平台实测 8/12，历史8/12回退点

## W245 平台实测（2026-10-25，用户回传）

平台保持 **8/12**，tc1/4/7/10 相比 W234 提速 **2.24/2.18/2.23/2.19 倍**。
四个小矩阵点合计由 9.08ms 降至 4.10419ms，提速 **2.21 倍**。
其余失分点未改善；小矩阵仍明显慢于榜单几百微秒的最优用时。

| tc | 结果 | 输出错误占比 | W245 用时 | 最优用时 |
|---|---|---|---|---|
| 1 | Pass | 0.00% | 1.09ms | 335.18us |
| 2 | Wrong Answer | 6.64% | 78.9ms | 488.07us |
| 3 | Wrong Answer | 100.00% | 4.03us | 2.12ms |
| 4 | Pass | 0.00% | 922.94us | 293.63us |
| 5 | Pass | 0.00% | 75.5ms | 736.75us |
| 6 | Pass | 0.00% | 1016ms | 1.24ms |
| 7 | Pass | 0.00% | 1.12ms | 344.22us |
| 8 | Wrong Answer | 5.47% | 80.4ms | 492.69us |
| 9 | Wrong Answer | 100.00% | 4.05us | 2.15ms |
| 10 | Pass | 0.00% | 971.25us | 312.88us |
| 11 | Pass | 0.00% | 70.9ms | 741.83us |
| 12 | Pass | 0.00% | 997ms | 1.24ms |

据此将 `eigh/best-submit-8of12/` 更新为 W245，四个源文件与
`eigh/variants/w245-smallvec/` 逐字节一致，另三个 CMake 与已测 ZIP 一致；原 W99 仍保留在 variants/w99-zbzero100。
平台实测包：`work/w245/w245-smallvec.zip`。
该结果不代表已解决 tc2/8 或开放 n>200；仍未达到 12/12。

## 源码 SHA-256

- `op_kernel/linalg_eigh.cpp`: `356a3da3b967e057a41608994fa780bd96001186aa4c55272601726727bdc032`
- `op_kernel/linalg_eigh_tiling.h`: `6e31436c2eb467ec00e65b491f9526f0dfa1c77dc6c50960638365b7f747eb25`
- `op_kernel/tiling_key_linalg_eigh.h`: `10ddb5be7cb82b9a3ee4b961e48d43412e940d58e076ca9da37681174c6cf315`
- `op_host/linalg_eigh.cpp`: `6287d31af2573aeeef620a2a0ba699d828231e775b2f68f489a1272de6e18e14`
