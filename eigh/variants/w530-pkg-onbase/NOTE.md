# w530-pkg-onbase —— n=256 cube 接线（未删死代码，393170B）

作者：w530（2026-11-01）
底座：`w525-ilp1b`（提交包形态的四件套副本，md5 `A21A37090D8631DE589C27849639D6D6`）
实体位置：`D:\cann2026\work\w530\cube200\pkg_onbase\`

> 本目录是**记录用**，不放代码。代码在 `work\w530\cube200\pkg_onbase\`。

## 说明

### 底座是哪一版

`w525\ilp1b`，真机 12/12 Pass、榜面 26.8700、rank 4 的那一版。本包**没有删它一个字节的算法行**，
只在三处做了**纯新增**：

| 文件 | 改动 | 字节 |
|---|---|---|
| `op_kernel/linalg_eigh_tiling.h` | `__has_include` 引 `kernel_tiling/kernel_tiling.h`；结构体**尾部**追加 `AscendC::tiling::TCubeTiling cubeTiling;` | 2 265 → 3 247（+982） |
| `op_host/linalg_eigh.cpp` | 引 `tiling/tiling_api.h`；`kind==1` 时 workspace 追加 `platform.GetLibApiWorkSpaceSize()`；`matmul_tiling::MatmulApiTiling` 求解 128×n×n 并覆盖 `usedCoreNum/singleCoreM/N/K` 四个字段 | 7 189 → 9 832（+2 643） |
| `op_kernel/linalg_eigh.cpp` | 新增 `EighCubeGate/EighCubeMul/EighCubeAic`（helpers）；`Process()` 的 `if ASCEND_IS_AIC { return; }` 改成「AIC 跑 24 次真实形状 GEMM + `PipeBarrier<PIPE_ALL>` + `CrossCoreSetFlag<0x2,PIPE_FIX>(0x6)`」；AIV 侧加 `CrossCoreWaitFlag(0x6)` | 387 249 → **393 170**（+5 921） |

补丁脚本可重放：`py -3 work\w530\cube200\apply_cube.py <pkg_dir>`（幂等）。

### 为什么改

`host: const uint32_t kind = (tiling->n > 200) ? 1u : 0u;` ⇒ **n=256 本来就是 kind=1 / MIX_AIC_1_2**，
AIC 本来就被唤醒、MIX 税费本来就已经付在那 188.5 ms 里，只是它一醒来立刻 `return` 空转。
所以给 n=256 挂 cube 的**边际成本是 0**；n=200 是 AIV_ONLY，挂 cube 要先改 host 判据
并付实测 +7.5%（14 372 → 15 446 µs）的 MIX 税 —— 本包因此**只动 n=256，n=200 一字节不碰**。

AIC 上跑的不是空探针，而是 **n=256 回代那一段分块 WY 三步法的真实形状**
（`W1 = V_pᵀ·X` / `W2 = Tneg·W1` / `X += V_p·W2`，8 面板 × 3 步 = 24 次 `IterateAll`）。
A/B/C 全在 workspace 的 16 MB 保留前缀内，**C 是 sink、AIV 侧从不回读**。

### 预期效果

- **数值**：与 ilp1b **逐位相同**（AIV 算法一行未改）。
- **耗时**：只增加 AIC 上 24 次 GEMM + AIV block 0 一次 `CrossCoreWaitFlag`；
  单次 `IterateAll` 若 ≈0.54–3 µs，总代价 13–72 µs，占 188.5 ms 的 ≤0.04%。
- **本包真正的产出是两组上机数据**：(a) `MatmulImpl` 实例化吃多少编译预算（实测源文件 +5 921 B）；
  (b) 这 24 次真实调用在 AIC 上到底多久。

### 本地验证

- hostsim **12/12 PASS**，12 格数值与 ilp1b 逐位相同（lam_err ≤2.80e-06 / orth ≤2.88e-05 / recon ≤2.70e-06）。
- `work\w530\cube200\cube_selftest.cpp`：`EighCubeMul` 的 trA/trB/行 stride/acc 语义
  对独立参考实现 **6/6 位精确**（rel 恰为 0），**2/2 负对照按预期算错**。

### 已知风险（必须上机验）

1. **393 170 B 是否在编译墙内**（实测墙 389 752 PASS / 396 578 TIMEOUT，两边界都挨着）⇒ 唯一的全有全无风险。
2. host 侧 `matmul_tiling::MatmulApiTiling` 的 API 齐全性（`SetMadType`、`SetBufferSpace` 最可能缺）。
3. `AscendC::tiling::TCubeTiling` 两端布局是否真的相同（不一致时**静默退化成 AIC 空转**，不报错）。
4. 跨核握手 `0x6` 在 n=256 这个 key 下是否成立（w492/pkg2 只在 n=15 验过同配置）。
5. `GetLibApiWorkSpaceSize()` 加进去后是否够（不足现象：`ErrCode=507035 [vector core exception]`）。

详见 `work\w530\cube200\NOTE.md`。
