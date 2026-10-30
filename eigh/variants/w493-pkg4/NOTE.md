# `w493-pkg4` — MIX 的 workspace 阶梯（一枪量四档）

## 底座

| 文件 | md5 | 说明 |
|---|---|---|
| `op_kernel/linalg_eigh.cpp` | `1ae936bb321a096749a7b83eafd8caef` | **= `w492-pkg3` 的 kernel，逐字节**（已编译通过的那一版） |
| `op_host/linalg_eigh.cpp` | `8ce33bb95408799fdbec7d89d4d759c3` | = `w486-s5g` 的 host + 一处 workspace 分级 |
| `op_kernel/linalg_eigh_tiling.h` | `5889a5f8231b7f5810d830554ba2cb27` | = s5g |
| `op_kernel/tiling_key_linalg_eigh.h` | `c6c571dd0ab2d307eeca93a2df4fa32b` | = s5g |

kernel 里带着（来自 pkg3）：`KERNEL_TYPE_MIX_AIC_1_2`、`if ASCEND_IS_AIC { return; }`、
`lib/matmul_intf.h` 等三个 include、以及一个 `PER_BLK = 0` 的死探针（不执行）。

## 要回答的问题：MIX 下 `currentWorkspace[0]` 到底能不能是 0

**对照实验早就在 pkg1 内部跑完了**（同一份 kernel、同一个 MIX，只有 workspace 申请量不同）：

| 提交 | `needGmWs` | n=50 | n=64 |
|---|---|---|---|
| `w492-pkg1` `6ae41179` | `n > 50` | ws=0 → **Wrong Answer** 58.29 µs | ws=32 MB → **Pass** 3 164.94 µs |
| `w492-pkg2` `6ae4155c` | `n > 64` | — | ws=0 → **Wrong Answer** 78.75 µs |
| `w492-pkg3` `6ae41ba0` | `n > 64` | — | ws=0 → **Wrong Answer** 76.80 µs |

⇒ **MIX 下 `currentWorkspace[0] = 0` 会破坏内存。** 框架为 MIX 生成的
`matmul::clearWorkspace(workspace)`（见 [CUBE_GLUE §10.2](../../../work/w480/CUBE_GLUE.md)）
需要一块真实的 workspace。n=15/16 在 ws=0 下仍 Pass，是因为它们的数据太小、越界写落在 slack 里。

厂商 MIX 参考实现的规范写法（`chunk_scaled_dot_kkt_tiling.cpp:401`）：

```cpp
const size_t workspaceSize = platform.GetLibApiWorkSpaceSize() + userWorkspace;
```

## 但「够大」的代价是线性收费的

pkg1 的 n=64 = **3 164.94 µs** vs s5g 的 **768.87 µs** ⇒ 32 MB 申请量**凭空多花 2 396 µs**。
kernel 侧从不读 `wsPadBytes`（`linalg_eigh.cpp:7401 / 7749 / 7750`），所以这纯粹是申请/清零开销，
≈ 13 GB/s，**与申请字节数成正比**。⇒ 无条件加 16 MB 会把 n=15（66 µs）打成 1 200+ µs。

## 本包的做法：按 n 分四档，一枪量掉阶梯

| n | `currentWorkspace[0]` | 读分点 | 若 Pass 说明 |
|---|---|---|---|
| ≤ 15 | 64 KB | tc01 + tc07 | floor 可以做到 ~0（+3 µs 量级） |
| ≤ 16 | 1 MB | tc04 + tc10 | 约 +75 µs |
| ≤ 50 | 4 MB | tc05 + tc11 | 约 +300 µs |
| ≤ 64 | `GetLibApiWorkSpaceSize()`（预期 16 MB） | tc02 + tc08 | 约 +1 200 µs，验证「必须够大」这一端 |
| > 64 | 32 MB（`needGmWs` 原样） | tc03/tc06/tc09/tc12 | 不变 |

**判读**：

- **全 12 格 Pass** ⇒ MIX 可用，且已经知道每一个 n 的最小可行 workspace ⇒ 下一枪可以直接上 cube。
- **大档 Pass、小档 WA** ⇒ 64 KB/1 MB/4 MB 都不够，floor 就是 `GetLibApiWorkSpaceSize()`
  ⇒ 需要重新算：MIX 给 8 个小 case 带来的加成能不能抵掉这个 1.2 ms 的固定税。
- **全 WA（含 n=15）** ⇒ 说明 pkg3 的 n=15 Pass 只是运气，MIX 这条路要先解决别的。

## 风险

1. **`platform.GetLibApiWorkSpaceSize()` 是否存在于 `PlatformAscendC`** —— 由厂商 MIX 参考实现反证，
   但本地无法编译 host（hostsim 只编 kernel TU），所以这条只能在真机上验。若不存在 ⇒ Compile Error。
2. 小档给太小可能造成**硬错误**而不是 WA，那样该格会 Error —— 仍然是有信息的读数。
3. n>64 仍是 32 MB，MIX 下与 pkg1 的 n=64 同构，预期安全。

## 结果

（见 `RESULT.md`，判题回来后由 `work\w480\recorder.py --write` 自动生成）
