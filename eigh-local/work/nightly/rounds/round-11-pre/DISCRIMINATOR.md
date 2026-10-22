# Round 11 — 判别实验报告（主控补充指导）

执行体: dsh (deepseek-v4.1-flash) · 2026-10-15
`submit/code` **零改动**（md5 `abfbf42c…` 未变；探针代码全部在 `work/nightly/state/r11probe/kprobe/`）

---

## 第一步 · 判别实验（必做）—— 已完成，结论明确

### 1. 复现

`n=128` 是否损坏**取决于 A 矩阵本身，不取决于 batch 大小**。
仿真每 batch 用 `seed + 0x1000*b` 生成，故 batch `b` 的矩阵与总 batch 数无关：

| 形状 | 结果 |
|---|---|
| n=128 batch=1 | **全绿** pr=1.000000，max_dev=1.163e-08 |
| n=128 batch=2 | 损坏 batch#1（dev=6.589e-02） |
| n=128 batch=4 | 损坏 batch#1,2 |
| n=128 batch=8 | 损坏 batch#1,2,7,8 |
| n=128 batch=16 | 损坏 batch#1,2,7,8（4/16） |

⇒ batch=1 全绿是**巧合**（恰好没抽到坏矩阵），不是"单矩阵不损坏"。
同一批坏矩阵在 batch=2/4/8/16 下 dev 数值完全一致（6.589e-02 / 3.990e-01），
证明损坏是**确定性的、数据驱动的**，与多核/多 batch 共享 workspace 无关
（仿真 `ICPU_RUN_KF(..., 1u, ...)` 单核顺序处理全部 batch，物理上不存在跨核竞争）。

### 2. 逐列诊断（n=128 batch=16）

```
pr: min=0.992615 max=1.000000 mean=0.998230
[1] colnorm dev: max=3.990e-01 at (batch=2, col=127)
    cols over 1e-3: 4/2048   over 5e-5: 4/2048   over 1e-6: 4/2048
    min column norm over all batches = 1.000000
[2] orthogonality: max|QtQ-I|=9.572e-01 at (batch=2, col=127)
    max residual |AQ - Q*diag(w)| = 6.714e+00

[3] distribution of largest colnorm deviations (top 10):
    batch= 2 col= 127 (n-1-col=  0) dev=3.990e-01 LAST
    batch= 8 col= 127 (n-1-col=  0) dev=2.800e-01 LAST
    batch= 7 col= 127 (n-1-col=  0) dev=1.966e-01 LAST
    batch= 1 col= 127 (n-1-col=  0) dev=6.589e-02 LAST
    batch=12 col=  41 (n-1-col= 86) dev=1.287e-08
    batch= 8 col=  67 (n-1-col= 60) dev=1.197e-08
    ...（其后全部 ~1e-08）
    last-4-columns dev: max=3.990e-01 mean=1.471e-02
    non-last-columns dev: max=1.287e-08 mean=3.016e-09
```

**分布形态判定：只有末列（col=n-1=127）异常，非末列最大仅 1.3e-08（正常浮点噪声）。
这是典型的「边界/末元素类」签名，不是多列散乱的算法类。**

任务书引用的 1.066 / 1.399 **精确复现**：实测 col127 范数 = 1.065887 / 1.398991。

### 3. 关键补充事实：本地的 .9336/.9801/.9453/.9804 就是这些坏矩阵

平台失分模式（n=64 .9453、n=128 .9804 等）与本地 n=128 batch16 的
mean pr=0.998230（4/16 batch 坏，每坏 batch 仅 1/128 列 × 4 个像素）同源。

---

## 第二步 · 分叉判定 → **越界/错位类**（非精度类）

### 逐段探针定位链（探针仅存在于 kprobe 副本，submit/code 未动）

| 探针位置 | 结果 |
|---|---|
| `M1DBacktransform` **之后** Q 末列范数² | 1.13611507 / 1.95717669 ← 坏 |
| `M1DBacktransform` **之前** Z 末列范数² | 1.13611484 / 1.9571768 ← **已坏** |
| dlaed0 阶段⑤ 最终重排 **之前** Z 末列 | 1.13611484 / 1.9571768 ← **已坏** |
| dlaed0 阶段③ 叶子输出（末 leaf, matsiz=16） | 1.00000012 ← **完好** |
| `M1DDlaed1` 返回后 `QLB` 末列范数² | 1.13611484 / 1.9571768 ← **已坏** |

**⇒ 损坏发生在 `M1DDlaed1` 内部（dlaed2/dlaed3），
不在回溯、不在最终重排、不在叶子 dsteqr、不在三对角化。**

### 根因定位：deflation 分支

在 `M1DDlaed2` 打出 `n / n1 / k / ctot[1..4]` 后，**完美相关**：

| batch | n | n1 | k | ctot[1..4] | 末列范数² |
|---|---|---|---|---|---|
| 坏 batch#1 | 128 | 64 | **127** | **[63,0,64,1]** | **1.13611484** |
| 坏 batch#2 | 128 | 64 | **127** | **[63,0,64,1]** | **1.9571768** |
| 坏 batch#7 | 128 | 64 | **127** | **[63,0,64,1]** | 1.966e-01 |
| 干净 batch | 128 | 64 | **128** | [64,0,64,0] | 0.99999994 |

**判据：当且仅当 `k=127 < n=128` 且 `ctot[4]=1`（恰好 deflate 掉一个根）时末列损坏。**

`k<128` 触发的正是 `dlaed2` 结尾这一段（`submit/code/op_kernel/linalg_eigh.cpp:2024-2027`）：

```cpp
if (k < n) {
    for (int64_t c = 1; c <= ctot[4]; ++c)
        for (int64_t r = 1; r <= n; ++r)
            tf_set(t, Qb + (r - 1) * n + (k + c),
                   tf_get(t, Q2B + iq1 + (c - 1) * n + (r - 1)));
    for (int64_t tt2 = k + 1; tt2 <= n; ++tt2)
        tf_set(t, DB + tt2, tf_get(t, ZB + tt2));
}
```

即：**被 deflate 的那个根的列（col k+1 = 128）由 type-4 通路写入，
而其模长算出来是 1.136/1.957 而非 1.0。** 未被 deflate 的 127 列全部完好（1e-08 级）。

### 已排除的假设（均有实测/算术证据）

- **workspace/GM 越界**：n=128 段布局实测需 99944 槽，wsSlots=99968，余量 24；`VB` 最大触达 16127 < 16384；`Q2B`(TMPB) 最大触达 8256 < 16392。全部在界内。
- **段别名**：`S` 段最大写 8128 < 16392；`S` 段与 `TMPB`(Q2B) 段地址不相交。
- **int32 段碰撞**：`IWORK/IQ/INDX/INDXC/INDXP/CTOT` 各占 n+8=136 槽，无重叠。
- **最终重排 INDXQ 非法**：实测每 batch `distinct=128, min=1, max=128`，是合法排列。
- **叶子 dsteqr 出错**：末 leaf（submat=113, matsiz=16）逐列范数² 全为 1.0。
- **多核/batch 共享竞争**：仿真单核顺序跑，损坏仍出现 ⇒ 非竞争类。

---

## 第三步 · 结论与建议方向

**本方向判定为「越界/错位类」⇒ 按主控指示，不做 two-float FMA 化。**

- **不是精度类**：非末列误差 1e-8 级（远优于平台 5e-3 判据），
  末列偏差 1e-1 级是**结构性错误**，two-float FMA 化（提升 1e-8→1e-10 量级）
  在此完全无济于事。
- **任务书原方案（GS 兜底重正交）确认为错误方向**：坏列残差 |AQ−Qw| = 6.7（O(1)），
  说明方向已错，GS 只改模长不改方向，必然产出假向量。gemini 审核者判断正确。

### 决定性隔离实验：参考实现同桌对照

把损坏的 batch#2 的 A 矩阵（`A_b2.npy`）喂给**仓库自带的 LAPACK 参考实现**
`work/dstedc/dstedc_lapack.py::solve_full_dstedc`（即 kernel 的移植蓝本）：

| 指标 | kernel（坏） | 参考实现（同矩阵） |
|---|---|---|
| col127 范数 | **1.398991** | **0.99999993** ✓ |
| max\|colnorm−1\| | 3.990e-01 | 6.827e-07 ✓ |
| max\|QᵀQ−I\| | 9.572e-01 | 1.365e-06 ✓ |
| 特征值 w vs numpy | 2.326e-07 ✓ | — |

**⇒ 算法本身没有问题；LAPACK 的 dstedc 路径能正确处理这个矩阵。
损坏是 kernel 移植在 `k<n`（deflation）分支上的实现 bug。**

（参考实现表中 `pr` 偏低是 Python 端 `R()` 粗糙的 float32 取整伪影，
其列范数与正交性均完美，不影响结论。）

### 精确定位后的修复入口（供下一轮，本轮按纪律不动代码）

问题收敛到 **`ctot[4]=1`（deflate 掉一个根）时，type-4 列的写入内容**。
怀疑点按优先级：

1. **`M1DDlaed2` 的 type-4 Q2 填充 / `k<n` 回写索引**（`linalg_eigh.cpp:2006-2027`）
   —— 需对照蓝本 `dstedc_lapack.py:956-968`（实测已逐行对照，索引形式一致，
   故需进一步比对**运行时 `iq1/iq2` 实际值与 `indxT` 内容**）。
2. **`M1DDlaed3` 对 `k=127` 的 secular 求解输出**：`dlaed3` 只写 Q 列 `1..k`，
   第 `k+1` 列由 type-4 通路补；需验证该列是否被 `dlaed3` 内部
   （`Qb + (i-1)*n + j`，`j≤k`）意外污染。
3. **`dlaed1` 的 `INDXQ` 在 `k=127` 下的 `Dlamrg(n1=k, n2=n-k)` 调用**
   —— 实测 INDXQ 是合法排列，但合法性不排除**语义映射错误**。

**建议下一轮的判别实验**：在 `k=127` 的坏 batch 上，打印
`iq1/iq2/indxT[1..n]/ctot[4] 对应列号`，并与 Python 参考实现
`dstedc_lapack.py::dlaed2` 在该 batch 上的同名量逐值对拍
（参考实现已具备，直接喂同一 A 矩阵即可）。

---

## 纪律遵守

- `submit/code` 零改动（md5 未变）。
- 未触碰规模守卫/workspace 布局/UB 驻留模型。
- 未改 `versions/` `docs/` `CHANGELOG.md`。
- 备份在 `work/nightly/rounds/round-11-pre/`。
- 探针副本与全部原始输出在 `work/nightly/state/r11probe/`。
