# NOTE — w462-wyprobe：f32 分块 WY 三对角化 + Q 累乘（实验函数，默认关闭）

结论先说：**新增一个函数 `M1DWyProbe`，由 `constexpr bool kProbeWy = false;` 总开关控制，默认不执行、
不接主流程、不影响原路径一个字节。** 打开后能在 hostsim 上跑完 `n>=128` 的 12 个形状（无崩、无 `[UB-OOB]`），
输出的三对角 diag/off-diag 与 `work/w461/wy.py`（numpy 参考实现，b=32）在良态矩阵上吻合到
`|Δd| ≈ 4.7e-4 (n=128) / 3.2e-3 (n=256)`，谱一致到 `1e-5`，`Q` 正交性 `≤ 6e-7`。
**没有设备算子编译验证**（本机无 CANN toolkit），见 §5。

## 1. 改动清单（只加不再删，全部由 `work\w462\make_w462.py` 生成）

| # | 位置（生成后行号） | 内容 |
|---|---|---|
| 1 | 6371 | `constexpr bool kProbeWy = false;`（总开关，默认关） |
| 2 | 6373–6657 | 新函数 `__aicore__ inline bool M1DWyProbe(...)`（285 行），占位在 `Process()` 之前 |
| 3 | 6976–6979 | 门控 `bool wyRan=false; if (kProbeWy && sub==0 && nSub==1 && n>=128 && gsec!=nullptr) { wyRan = M1DWyProbe(n, srcA, uplo, wsB + AB, gmQ, W, tQbV, tSecV); }` |
| 4 | 6980–6984 | `if (!wyRan) { (void)M1DSolve2Gm(...); }`（原调用被**原样包一层**，一字未改） |

- 文件从 288 303 B / 6 706 行 → 313 663 B / 7 037 行（生成器 F4 断言：diff 只有 `+331 / -0` 行，
  且 `--no-probe` 回滚写出的文件与 `w445-steqrvec` 原文件 **逐字节相同**）。
- 入口签名：`M1DWyProbe(int64_t n, const __gm__ float* aIn, uint32_t uplo, __gm__ float* aWork,
  __gm__ float* qGm, LocalTensor<float>& dOut, LocalTensor<float>& big1, LocalTensor<float>& big2)`。
- 三个 flag：`evW = EVENT_ID4`（`M1DBacktransformVec` 之外无人用；probe 路径到不了那里），
  只用 `SetFlag/WaitFlag` 成对立即等待，不碰 `EVENT_ID5/6/7`、`evB`、`evG`、`evDma`。

## 2. UB 账（零新增平面：借 `tQbV` 与 `tSecV`）

`big1 = tQbV`（`qbFloats` 个 float）切成 `Apan(32n) | Vt(32Lp) | Wt(32Lp) | At(32Lp)`；
`big2 = tSecV` 切成 `Tb(b*b) | ac | vnew | yw | ww | tv | vz | dcol | ecol | coefV | coefW | taus`。
两处借用都在 `M1DSolve2Gm` 被顶替时是死区，函数入口用 `GetSize()` 双保险（不够就 `return false` 落回原路径）。

| n | qbFloats | Apan+3×Vt | 装得下 | tSecV | Tb+8Lp+3b | 装得下 | probe 占用 | Process() 计划 |
|---|---|---|---|---|---|---|---|---|
| 128 | 16 384 | 16 384 | ✓ | 3 248 | 2 144 | ✓ | 74 112 B | 85 408 B |
| 200 | 25 600 | 25 600 | ✓ | 3 680 | 2 720 | ✓ | 113 280 B | 127 456 B |
| 256 | 32 768 | 32 768 | ✓ | 4 016 | 3 168 | ✓ | 143 744 B | 160 160 B / 188 416 B |

峰值 = 35 936 float = 143 744 B（n=256），与 SPEC §5 的 35 944 / 143 776 B 差 8 float（β/τ 槽），
**UB 计划没变，`InitBuffer` 一个没加。**

## 3. 三份自审计（生成器每次跑都过）

1. **对齐审计**：`work\w436\alignscan.py` 全文件命中数 **0 = 基座 0**；另写独立穷举器
   `work\w462\scan8.py`，对 n=128/200/256 逐条检查 VEC 偏移、平面子基址、DMA 的 GM 基址/stride、
   `(b-pc)%8`、`gapJ==j`、P3/P4 帧行列不越界 → **0 违例**。（`Lp = ceil8(n)` 而非 SPEC 的 `ceil64(n)`：
   ceil64 在 n=200 需 30 976 float > 25 600 装不下；ceil8 仍是 8 对齐，且 n=128/200/256 恰好 `Lp == n`。）
2. **flag 审计**：26 对 `SetFlag/WaitFlag`，全部落在 `evW = EVENT_ID4` 上，`Set` 后立刻 `Wait`
   （串行化但绝对正确），种类只有 `MTE2_S / MTE3_S / S_MTE2 / S_MTE3 / S_V / V_MTE2 / V_S`；
   代码区（剥掉注释）无 `EVENT_ID5/6/7`、无 `evB/evG/evDma`。
3. **UB 审计**：见 §2 表，生成器每次重算。

## 3.5 与 `work\w461\wy.py` 的数值对拍（hostsim，`work\w462\check462.py`）

probe 输出的是**三对角化**（`d`→W 槽，`Q`→特征向量槽），所以对拍的是 `wy.py` 的 `d/e/Q`，
不是 scipy 特征值。不变量取 `QᵀAQ` 的三对角性 + 谱：

| 形状 | `|Δd|` | `band(≥2)` | `|QᵀQ−I|` | 谱 `|Δλ|` |
|---|---|---|---|---|
| n=128 mode0 | 4.7e-4 | 2.5e-6 | 4.9e-7 | 1.7e-6 |
| n=200 mode0 | 6.4e-4 | 3.1e-6 | 6.6e-7 | 2.1e-6 |
| n=256 mode0 | 3.2e-3 | 4.1e-6 | 6.3e-7 | 2.8e-6 |
| n=256 mode1（κ≈1e9） | 26（另一个合法三对角形式） | 2.0e-5 | 5.5e-7 | 1.2e-5 |

`|Δd| ≈ κ(三对角形式)·n·eps`，是 f32 顺序累加的固有误差（`mode1` 谱最小间隙 3.6e-8、`‖A‖=35`，
任何 f32 实现都无法复现同一个三对角形式）；**谱一致到 1e-5、非三对角带 1e-5 说明 Q 与 d 自洽**：
`diag(QᵀAQ)` 与 kernel 的 `d` 相差 ≤ 9e-5。

## 4. `kProbeWy = false` 自证

- 生成器 `--no-probe` 回滚 → 与 `w445-steqrvec\linalg_eigh.cpp` **逐字节相等**（`assert` 通过）。
- 关闸门跑题面判据：`py -3 work\w95\presubmit.py "...\w462-wyprobe" --expect=12 --expect-plat=8`
  → 「题面判据合计 12 / 运行失败 0」，且**与基座 `w445-steqrvec` 在同一脚本下逐项相同的判决**：
  devcheck PASS、suite（本地 12/12 题面判据通过，平台代理 0/12 < 底线 8 → 该条目本就是 FAIL）、
  guard PASS；基座跑出的是同一行 `题面判据 12/12 ；平台代理 0/12`（基线如此，不是本变体引入）。
- 开闸门（`kProbeWy = true`，只在临时副本 `work\w462\_on` 打开）12 形状：`n = 15/16/50/64`
  全部 PASS 且**完全不进 probe**；`n = 200/256` 空白跑完、`fin yes`、`orth ≤ 1.4e-5`、无 `[UB-OOB]`，
  但 `lam_err/recon` 判 FAIL —— **这是设计使然**：probe 只做三对角化（把 d 写进 W、Q 写进 gmQ），
  后面 dstedc 求特征值/特征向量那一段被它跳过了，所以"特征值"位上是三对角线而不是特征值。

## 5. 卡点 / 下一步

1. **没有 Mmad**：SPEC 的三处 `Mmad`（P1.d 的 `A_tile·v`、P3 的 `V Wᵀ + W Vᵀ`、P4 的 `(QV)T·Vᵀ`）
   在本机存根里不存在，CANN toolkit 也没有 ⇒ 本变体用**同下标同顺序的标量累加**实现（数学等价、
   数值正确），本机**只能证明结构与数值，不能证明性能**。上设备前需要把这三处换成 `Mmad`，
   并保留 `Lp = ceil8(n)` 的 8 对齐（cube 需要 frac 对齐的 16/32）。
2. **SPEC P4 勘误**：SPEC 写 `Q[:, 0:]`，但 per-block 帧原点在 `j`，实际必须写 `Q[:, j:]`
   （否则非首块会把已累乘的列再改一遍）。本实现按 `j` 起。
3. **f32 精度**：d/e 的误差 ≈ `κ(三对角形式) · n · eps`。n=256 `mode=1`（谱最小间隙 3.6e-8、
   `‖A‖=35`，κ ≈ 1e9）下我的 d 与 wy.py 的 d **本来就是两个不同的合法三对角形式**（谱一致到 1.2e-5）；
   `mode=0` 下 `|Δd| = 3.2e-3`、`|Δe| = 2.4e-3`、`band(≥2) = 4.1e-6`。这不是 bug，是 f32 顺序累加的固有误差。
4. **本函数按顺序分块**（`nb = ceil((n-1)/b)`），与 SPEC 一致；`sub != 0` 或 `nSub != 1` 或 `n < 128`
   一律落回 `M1DSolve2Gm` 原路径，未做多 subblock 拆分。

## 6. 复算命令

```
py -3 work\w462\make_w462.py                     # 重新生成 + 三审计 + 回滚自证
py -3 work\w462\scan8.py                         # 独立 8 对齐穷举
py -3 -c "import run as R; ..." (见 work\w462\check462.py)
py -3 work\w95\presubmit.py "cann-eigh-w27\eigh\variants\w462-wyprobe" --expect=12 --expect-plat=8
py -3 work\w462\pack462.py                       # 打包到 work\w462\project
```
