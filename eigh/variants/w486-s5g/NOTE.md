# w486-s5g —— 单变量：`SetBlockDim` 40 -> 20

- **底座**：`w486-s5f`（kernel md5 `2c814ddec12691d070da630aa84f8afc`，351 330 B）
- **改动**：`op_host_linalg_eigh.cpp` 一处
  ```diff
  -        context->SetBlockDim(num_cores_aiv);
  +        context->SetBlockDim(num_cores_aiv / 2);
  ```
  kernel / `linalg_eigh_tiling.h` / `tiling_key_linalg_eigh.h` **逐字节复制，一字未动**；
  `tiling->numBlocks` **保持 40**（不跟着改，否则就不是单变量了）。
- **动机**：冒烟包 `6ae41179…`（WA）在 tc01 n=15 读到 67.67 µs（我们 72.36，**−6.5%**）、
  tc04 n=16 读到 59.43（我们 64.28，**−7.5%**）。它相对 s4 的改动里，
  `SetMadType`/`SetHF32` 是 cube 专用、`needGmWs` 在 n=15/16 是 false、探针谓词是 `n==200`，
  **唯一对 n<=64 可能生效的变量就是 blockDim 40 -> 20**。
- **预期效果**：小 n（n<=64 全 UB 路径）快 5~8%；按 n=15 的 ratio 0.614->0.657、
  n=16 的 0.729->0.789 折算约 **+1.5 ~ 2 分**。n>64 应当基本无感（见下）。
- **风险分析（已逐条读过 kernel，结论是零数值风险）**：
  1. `parOk` 在 kernel 里是 **`const bool parOk = false;`**（L7542，硬关），所以
     `nSub == 1`、`sub == 0` —— **矩阵内没有跨核并行**，不存在「少开核就少算一块」。
  2. `blkNum = GetBlockNum()`（运行时取 blockDim），**不是** `tiling->numBlocks`。
     所以 `tiling->numBlocks = 40` 对 kernel 是**死变量**，保持 40 真的什么都不影响
     （grep 全 kernel 无一处读 `numBlocks`）。
  3. 批循环 `for (b = blkIdx; b < batch; b += blkNum)`：batch=1 时只有 block 0 干活、
     其余 19 个空转 ⇒ 输出与 40 核**逐字节相同**。batch > 20 时 block i 依次处理
     b = i, i+20, ... 仍然全覆盖（`wsB = b % blkNum` 的 slice 复用是同一 block 内串行，
     有 `WaitFlag<MTE3_S>` 隔开）⇒ 也不漏算。
  4. 唯一真变化：**workspace 的 `numSlices = min(batch, num_cores_aiv)` 不变**（host 里
     `num_cores_aiv` 仍是 40）⇒ 申请量不变，不省内存也不越界。
- **预期风险**：若真机上 `SetBlockDim(20)` 与 AIV 物理核数约束冲突（必须是 2 的倍数、
  且 <= 40），则可能直接 Runtime Error —— 这是我们唯一没底的一条。
  回退方式：把 `/ 2` 去掉即可，零代价。
- **本地闸门（已跑）**：见下节。
- **生成方式**：`py -3 work\w486\gen_s5g.py`

## 本地闸门（2026-10-30）

| 检查 | 命令 | 结果 |
|---|---|---|
| 八格逐字节 vs s5f | `py -3 work\w486\bitcmp.py w486-s5f w486-s5g 15 16 50 64` | **8/8 逐字节相同** |
| 隐藏 n 抽查 | `py -3 work\w486\chk_n.py --cmp w486-s5f --blob w486-s5g 1 7 8 24 33 40 47 56 63` | **18/18 PASS，且全部逐字节相同**（含 s5 上会红的 8/24/56，s5f 已修） |

⚠️ **必须说清这条闸门的含金量**：hostsim 只编译 kernel TU，**根本不编译 `op_host_*.cpp`**，
所以「八格逐字节相同」只证明 **kernel 没被动过**，对这个 host 改动**零信号**。
这一版的真信号只能来自真机（正是要烧名额的原因）。
