# w106-tridiagfast —— 三对角化 GM 标量访问 11.35 M → 0.100 M（n>200 专用）

底座 `w100-g256zb`。**只改三对角化**（`n>200` 走新快路），n≤200 与 w100 **逐位相同**。
`linalg_eigh.cpp` +195 −8 行：新增 `M1DTridiagFast`（约 150 行）、`tfF_get/tfF_set`，
`M1DTridiagPar` 加一个 `ubAux` 形参（复用回溯的 `tQbV` tile，**UB 占用不变 147 168 B**）。

## 1. 依据（为什么要向量化）

`docs/W46-W49-性能剖析-20261022.md §2` 真机标定：标量运算 ≈ 50 ns/次，**与放 GM 还是 UB 无关**；
块搬运很便宜。⇒ 把 A 搬进 UB 再标量算没有收益（w46/w47 已证），唯一杠杆是**向量指令**。
原 `M1DTridiagPar` 每步 `1.5·act²` 次标量访问（matvec `act²` + 秩2更新读 `act²/2`+写 `act²/2`），
n=256 合计 **11.350 M**（实测计数：norm 0.132 M / matvec 5.593 M / update 5.625 M）。

## 2. 改法（方向 1 + 方向 3 合并）

1. **A 改 f32 全对称**：n>200 时 `AB` 段的**前 n² 个 float** 存 A（lo 恒 0），
   workspace/tiling 尺寸**不变**（原 two-float 段 2n² float 只用一半）。载入段与
   对角线/D/E 提取跟着改。
2. **matvec 用「行散射」Axpy**：A 对称 ⇒ 逐行 `acc[c] += A[r][c]·v[r]` 得到的正是
   `Aᵀv = A·v`，**一行一条 Axpy，不需要任何归约指令**（因此只用 `Axpy`+`DataCopyPad`
   两个本文件早已验证过的接口，没有引入 `ReduceSum/Mul` 之类未验证原语）。
3. **秩2更新改 Axpy**：`A[r][beg..n) −= u_r·v + v_r·u`，一行两条；16 行一块 DMA 进出，
   UB 行跨距取 8 的倍数（32B 对齐）。
4. 只有「列范数 / α / v」仍是标量（跨列无法向量化）：每步 O(act) 次 GM 读。
5. 同步写全：`S_V/V_S/MTE2_V/V_MTE2/V_MTE3/MTE3_V/MTE3_S`，事件 id 用 **EVENT_ID7**。

## 3. 计数 / 耗时（`work/w106/mkprof.py`，f32 A 访问点也计数）

| n=256 单矩阵 | w100 | w106 |
|---|---|---|
| 三对角化 GM 标量访问 | **11.350 M**（rd 8.42 / wr 2.93） | **0.100 M**（rd 66 043 / wr 34 941） |
| 全 kernel 累计 | 19.90 M | **8.60 M** |
| 向量/搬运 | 0 | Axpy ≈96.4 k 条，DataCopyPad ≈96.4 次 |
| 本地分段（b=1） | tridiag 19.5 ms / dstedc 94.1 / 回溯 3.8 / MGS 0.4 = 117.8 | **tridiag 4.7 ms** / dstedc 92.6 / 回溯 4.0 / MGS 0.4 = 101.9 |
| 本地 kernel_ms（5 次最小，交替跑） | b=4 457.9 / 460.9；b=1 115.2 | **397.2（0.867×）/ 395.6（0.858×）**；103.8（0.902×） |
| UB | 147 168 B | 147 168 B |

按平台 59 ns/次模型：三对角 **670 ms → 5.9 ms**/矩阵；整矩阵 19.9 M→8.6 M（≈1171→508 ms）。
**注意**：本地 hostsim 里 `__gm__` 就是普通内存，测不出 50 ns 的 GM 标量代价，所以本地总比值
只有 0.86×（本地 dstedc 段占 91%），**不能用本地总比值评估这一刀**。

## 4. 验收（全过）

- `judge_metric.py --sweep`（平台口径）：n=16/15/50×3/64(L,U)/200×2/256×2 全 **PASS**
  （n=256：lamfail 0、worst ratio 0.01、orth 1.5e-05、refac 1.2e-06）。
- 12 个线上 shape 全 PASS；n≤200 的 8 组与 w100 **逐位相同**（lam_diff 0、V_diff 0）。
- 投毒 `EIGH_WS_POISON=nan/big/rand`：n=256 b=1、n=200 b=2 输出**逐字节一致**。
- `check_toolchain_symbols.py` OK；blocks=1 / blocks=40 输出逐字节一致。
- 另扫 n=201..255、mode 1/2、对角/单位/块对角/1e30 垃圾三角 全 PASS。

## 5. 未验证 / 风险

- **真机没跑**：DMA ≈96 k 次/矩阵、Axpy ≈96 k 条/矩阵的开销不在 59 ns 模型里。
  若每次 DMA 固定开销 ~0.15 µs ⇒ +15 ms/矩阵（无碍）；若 ≥2 µs ⇒ +200 ms/矩阵（仍优于 670 ms）。
  同步语句（SetFlag/WaitFlag）本地是空操作，**只能真机验**。
- 三对角化改 f32 后 λ 精度 5.7e-08 → 1.7e-07（判据 1e-4，余量 ~600×）。
- 合并/dstedc 段仍是 8.30 M（未动，另一个子代理负责）：n=256 全 kernel 仍 8.6 M ⇒
  按 59 ns 约 508 ms/矩阵，**要进 300 ms 仍需合并段降到 ≤4.4 M**。
