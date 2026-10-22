# VP-502 · g02-lastslot-decomp — nk-1 误差分解（R 对角 / C / 除法）

**结论（先看）**：被验假设 **REFUTED**。nk-1 槽的误差 **不是** 由最后 pivot `R[n-1][n-1]` 的 f32 表示误差放大造成的：
把 R 对角改成 f64 计算只拿回 **0.7%**（18 个 case 的改善倍数 0.19x–4.91x，中位数 1.27x，方向不稳定），
而假设要求的是 **10x–100x（1~2 个数量级）**。真正占 >50% 的是 **C = Qᵀb 分子**（元素级误差预算 96.0%），
其误差又继承自 **f32 的 QR 反射器/列更新路径**（只把 C 的累加换成 f64 仅拿回 6.2%；把整条 R 侧/反射器路径换成 f64 拿回 96.6%）。
J1–J4 四条判据全部满足 ⇒ 本实例 verdict = PASS（判据满足），假设本身被证伪。

---

## 1. 被测对象（只读）

`/home/wzh/go/cannjudge/lstsq/submit/code/op_kernel/linalg_lstsq.cpp`
（md5 `ef23678c78bb0d7e0d8643c78b452812`）：

- L175–255 Householder QR（列主序 AT 工作区 in-place；同一组反射器同时作用于 A 的右侧列与 **B 的全部列** ⇒ C = QᵀB）
- L183–189 `ss/ssC` 用 `tsum_add`（TwoSum）补偿累加后 `nrm = sqrt(ss + ssC)`，`alpha = ±nrm` ← **R 对角就是这里**
- L18–23 `tsum_add`
- L259–283 回代 `R X = C`（L270 除法 `X[jj] / R[jj][j]`）

## 2. 复刻器（J1）

`sim_qr.cpp`（本目录，g++ `-O2 -ffp-contract=off -fno-fast-math`，x86-64 SSE binary32）：

- 每一步都显式 round 到 f32（`float` 变量 + 禁止 FMA 收缩）；`tsum_add` 与 kernel 逐字同序；
  回代按列、`jj = n-1 … 0`，`X[i] -= R[i][jj] * xj`。
- 6 组 shape × 3 seed = **18 个 case**（生成器与 `lstsq/local/numpy_ref.py::make_matrix` 同构：
  Q1(m×n)·diag(logspace(1, -log10 cond))·Q2ᵀ，再量化成 f32）：

| shape | m | n | k | cond |
|---|---|---|---|---|
| S1 | 32 | 16 | 4 | 1e2 |
| S2 | 128 | 64 | 4 | 1e2 |
| S3 | 192 | 96 | 4 | 1e2 |
| S4 | 192 | 96 | 4 | 1e4 ← 真实 c1 量级（|R_nn|≈1e-2、x[n-1]≈4e2） |
| S5 | 512 | 256 | 4 | 1e3 |
| S6 | 128 | 64 | 64 | 1e2（k 上界） |

seed = 20261017 / 20261018 / 20261019。

**语义对拍**（`--validate`，输入取自 `local/ref/*.npz` 的 numpy `lstsq(gels)` golden，
用 `npz2bin.py` 以纯标准库解 `.npy`）：

```
f64_on_f64input       m=32  n=16  k=4  rel_all=6.277e-13
f64_on_f64input       m=192 n=96  k=4  rel_all=2.529e-12
f64_on_f64input       m=128 n=64  k=4  rel_all=2.018e-10     # 算法语义 = numpy gels
f32_kernel_replica    m=192 n=96  k=4  rel_all=2.537e-03 rel_nk1=2.365e-06 hard=1/384
```
即 f32 复刻在真实 c1 形状（192×96×4）上恰好 **1/384 个元素超容差**（真机 c1 也正是每 batch 1 个元素出错，
见 `explore/lstsq/n-lastslot-trigger.md` / VP-301/VP-302）；VP-206/VP-209 另已验证同一复刻器与 CPU-sim 逐位相同
（0/256、0/512、0/800 mismatch，本实例未重跑）。

## 3. 四个对照（J2）

| 变体 | 含义 | 实现 |
|---|---|---|
| a_base | 基线：全 f32（kernel 原样） | `Opt32{}` |
| b_diag64 | **仅 R 对角**用 f64 累加+开方，再存 f32 | `diag64all`：`ss` 用 double 累加 f32 列、`sqrt` double、`alpha=float(±nrm)`；`v0/beta/列更新/回代` 全部保持 f32 |
| c_c64 | **仅 C** 用 f64（B 列投影与回代分子） | `c64`：BT 以 double 存储、dot/更新 double；回代读 double C |
| d_div64 | **仅回代除法**用 f64 | `div64`：`xj = float(double(X[jj]) / double(R[jj][j]))` |

附加（用于归因，非 J2 要求）：
`e_diag64_last`（只把 **最后一个** pivot 用 f64）、`f_Rf64`（整条 R 侧：A 列更新 + 对角 + 回代算术全 f64，C 仍 f32 量化）、
`g_all64`（全 f64，仅剩输入/输出量化 → 误差地板）。

## 4. 结果（J3）—— nk-1 相对误差与匹配数

`mean rel_nk1`（18 case 均值，nk-1 = 解的最后一行 `x[n-1][:k]` 的最大相对误差）：

| 变体 | mean rel_nk1 | 相对基线改善 | match（位相同 / 总元素） | 硬超差计数 |
|---|---|---|---|---|
| a_base | 4.071e-04 | — | 0.0110 | 1049 / 18624 |
| b_diag64 | 4.042e-04 | **0.7%** | 0.0111 | 1080 |
| c_c64 | 3.820e-04 | **6.2%** | 0.0118 | 1052 |
| d_div64 | 4.071e-04 | **0.0%**（18/18 逐位相同） | 0.0110 | 1049 |
| e_diag64_last | 4.071e-04 | **0.0%**（1.00x–1.02x） | 0.0110 | 1049 |
| f_Rf64 | 1.401e-05 | 96.6% | 0.0861 | 8 |
| g_all64 | 3.941e-08 | 100% | 1.0000 | 0 |

逐 case 改善倍数（a/b）：min **0.19x**、中位 **1.27x**、max **4.91x**（假设预期 10x–100x）；
a/d 恒 1.00x（逐位相同）；a/f 中位 19.9x，S4 达 924x。

per-shape（3 seed 均值，详见 `per_shape.txt`）：

```
shape             cond    a_base     b_diag64    c_c64      d_div64    e_last     f_Rf64     base/b  base/e  base/c
S1 32x16x4        1e2   3.541e-06  3.840e-06  3.440e-06  3.541e-06  3.499e-06  4.491e-07   0.92x   1.01x   1.03x
S2 128x64x4       1e2   1.719e-05  1.302e-05  1.718e-05  1.719e-05  1.719e-05  1.934e-06   1.32x   1.00x   1.00x
S3 192x96x4       1e2   5.489e-06  5.923e-06  5.532e-06  5.489e-06  5.489e-06  5.742e-07   0.93x   1.00x   0.99x
S4 192x96x4       1e4   8.718e-04  1.508e-03  8.708e-04  8.718e-04  8.718e-04  9.429e-07   0.58x   1.00x   1.00x
S5 512x256x4      1e3   1.410e-04  2.222e-04  1.402e-04  1.410e-04  1.407e-04  1.186e-06   0.63x   1.00x   1.01x
S6 128x64x64      1e2   1.404e-03  6.727e-04  1.255e-03  1.404e-03  1.404e-03  7.897e-05   2.09x   1.00x   1.12x
```

要点：**b 在 4/6 个 shape 上反而更差**（0.58x–0.93x），只有 S2/S6 小幅变好；`e`（只修最后 pivot）恒等于基线。
`d` 与基线**逐位相同**（与 W20-V216「two-float 除法校正 pr 逐位不变」的历史实测一致）。

## 5. 主贡献项（J4）

nk-1 槽一阶分解：`x[n-1][c] = C[n-1][c] / R[n-1][n-1]` ⇒ `δx/x ≈ δC/C − δR/R`。
第三个可加项 `δ_div` 由变体 d 实测为 **0**（逐位相同），故预算分三项（18 case 均值，逐 case 见 `decomp_table.json` 的 `diag` 段）：

| 项 | 定义 | 均值 e | 预算占比 | 区间（逐 case） |
|---|---|---|---|---|
| R 对角「算术」误差（f64 计算可拿掉的部分） | `|alpha_b − alpha_base| / |alpha|` | 2.2e-07 | **2.15%** | 0.08%–6.3% |
| R 对角残差（f32 存储 1 ulp + 上游列污染） | `|alpha_b − R_nn^f64| / |R_nn|` | 1.6e-06 | **1.83%** | 0.2%–4.5% |
| **C 分子** | `max_c |C_base − C_f64| / |C|` | 4.1e-04 | **96.0%** | 90.5%–99.8% |
| 回代除法 | 变体 d 实测 | ≤1 ulp | **0.00%** | 0/18 改变 |

⇒ **主贡献项 = C 分子（96.0% > 50%）**，R 对角（含其 f32 表示误差）合计 ≤4%，除法 0%。
`mean eR = 1.6e-06` 说明 R 对角本身的相对误差只有几个 ulp 量级，根本没有被「放大」；而 `eC` 大它 250 倍。

**C 的误差是从哪来的**：变体 c（C 用 f64 累加，反射器仍 f32）只拿回 6.2%，说明 C 自身的累加不是瓶颈；
变体 f（A 列更新/反射器/对角/回代算术全 f64，C 仍 f32 量化）拿回 96.6%，说明 C 的误差是**由 f32 反射器 v 继承**的
（v 由被 f32 列更新污染的 A 列算出）。这与 VP-206 的 QR:回代 = 1095 : 1 分段落点一致。

### 最小改动方向（不实现 kernel）

1. **不要动 R 对角**：单独 f64 化收益 0.7%（且 4/6 shape 变差），只修最后 pivot 收益 0.0%，理论天花板也只到 `1 − eR/(eR+eC) ≈ 2–4%`。
2. **不要动除法**：逐位相同（0.0%），与 V216 历史实测一致。
3. **唯一有效的杠杆是「QR 变换列的累加精度」**——即 A 列的 Householder 更新与由它导出的反射器 v：
   把列更新改成 f64 累加 + f32 存储（等价于 `f_Rf64`），模型上限 **96.6%**；只改 C=QᵀB 的投影（two-float / f64 dot）上限仅 **6.2%**
   （与 VP-303「two-float 投影补偿 ±10% 噪声」一致，是死路）。

## 6. 口径与限制

- nk-1 = 解 `solution[n-1][:]`（最后一行 k 个元素）；`match` = 与 `float32(f64 参照)` **逐位相同**的元素数 / (n·k)。
- 「硬超差」= `|dx| > 1e-4 + 1e-4·|x_f64|`（题面容差）。
- R 对角在所有变体里都以 f32 **存储**，1 ulp 表示误差（≈6e-8）必然存在 ⇒ 任何「只改对角」的方案都被这一 ulp 与 C 的误差夹住。
- 真实平台 case 数据未知；shape/cond 取自 `local/ref/manifest.json` 的 5 档 + 边界；S4 的 cond=1e4 超出题面 cond≤1e3 契约，
  但复现了真实 c1 的 |R_nn|≈1e-2 / x[n-1]≈4e2 量级（见 `explore/lstsq/n-lastslot-trigger.md`、VP-301 reading.md）。
- 平台 c1 的真实失败还牵涉写回路径（VP-302 已证 V61 的跃升来自 ubSol 写回而非纯数值），本实例只判数值分解，不主张复现 c1 的 pr。

## 7. 复现

```bash
cd instances/VP-502/evidence
g++ -O2 -std=c++17 -ffp-contract=off -fno-fast-math -Wall -Wextra sim_qr.cpp -o /tmp/w23/vp502/sim_qr
/tmp/w23/vp502/sim_qr /tmp/w23/vp502/decomp_table.json          # 18 case × 7 变体 → decomp_table.json
python3 summarize.py /tmp/w23/vp502/decomp_table.json           # 逐 case 表
python3 per_shape.py /tmp/w23/vp502/decomp_table.json           # 按 shape 聚合 + 改善倍数
python3 npz2bin.py /home/wzh/go/cannjudge/lstsq/local/ref/G2a.npz /tmp/w23/vp502/G2a.bin
/tmp/w23/vp502/sim_qr --validate /tmp/w23/vp502/G2a.bin         # 对 numpy gels golden 语义对拍
```
全程 `run.log` 保存原始输出；耗时 1.3 s/18 case；无模型通道调用（cost_tokens_est = 0）。
