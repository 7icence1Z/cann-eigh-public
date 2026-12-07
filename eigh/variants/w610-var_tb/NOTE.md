# w610-var_tb —— Sturm 折半树 63 条独立 Add 折叠成 1 条带 repeat 的 Add（n>=49 生效）

> **[骨架]** 本文件由 `work\w480\note.py` 建立；下面的「说明」段需要负责的 agent 补写。
> 底座：`w607-pkg_vT`。

## 说明

> 作者：主 agent（w610 轮）。**包位置 `work\w610\var_tb\`**，7 文件整目录拷贝自 `work\w607\pkg_vT`。

### 底座与差异

底座 = `w607\pkg_vT`（kernel `58dcfc508c1def90dc5311b3d8998aef`，367 396 B，7 655 行，出货版 34.34 / rank 4）。
**只改了 `op_kernel/linalg_eigh.cpp` 一处**：`M1DSturmScan` 里的折半求和树。

源码位置：`pkg_vT` L4410-4420（改后 `var_tb` 的 `const int64_t hf = h / 2;` 在 L4411，树体在 L4419-4434）。

```cpp
// 旧（pkg_vT L4410-4420）—— 每层 hf 条独立 Add
for (int64_t h = n; h > 1; ) {
    const int64_t hf = h / 2;
    for (int64_t j = 0; j < hf; ++j) {
        AscendC::Add(Sm[PM + j * kSturmLanes], Sm[PM + j * kSturmLanes],
                     Sm[PM + (hf + j) * kSturmLanes], c64);
    }
    if ((h & 1) != 0) { AscendC::Add(Sm[PM], Sm[PM], Sm[PM + (h - 1) * kSturmLanes], c64); }
    h = hf;
}
```

改后那一层折半加法写成**一条带 repeat 的 Level-0 `Add`**（`rs = kSturmLanes/8 = 8`，
三个 `blkStride` 都是 1、三个 `repStride` 都是 8）：

```cpp
const uint8_t rs = static_cast<uint8_t>(kSturmLanes / 8);   // 64 float = 8 个 32B 块
AscendC::BinaryRepeatParams rpT;
rpT.dstBlkStride = 1; rpT.src0BlkStride = 1; rpT.src1BlkStride = 1;
rpT.dstRepStride = rs; rpT.src0RepStride = rs; rpT.src1RepStride = rs;
AscendC::Add(Sm[PM], Sm[PM], Sm[PM + hf * kSturmLanes], c64, static_cast<uint8_t>(hf), rpT);
```

### 为什么能省

这一层的 `hf` 条折半加法**两两独立**（dst = 行 j，两源 = 行 j 与行 hf+j，j 互不相干），
而相邻 j 的行距恒为 `kSturmLanes` = 64 float = 8 个 32 B DataBlock，正好满足 repeat 形式的
「每迭代前进 8 块」。操作数、相加顺序、掩码宽度全同 ⇒ **算术逐位不变**，只是发射次数从 hf 降到 1。

### 为什么是这里（依据）

`M1DSturmScan` 在 n=64 是 **3 281 条 / 42.8 %**（17 轮 × 63 行 × 3 条 Div/Sub/Add + 每轮的折半树），
在 n=50 也占约 43%。其中行递推 `piv_i = A_i − e²_i/piv_{i−1}` 的 `Div`+`Sub` 是**真串行下界**
（`vT` 已经把对角铺行合成一条 Level-0 `Add`，行循环降到 2 条链上 op，见 AGENTS.md §9①）。
剩下的就只剩每轮末尾那棵树 —— 它是**独立语句**，是整块里唯一还能合批的东西。

自证：`n=64` 省 **966 条**（3 213 → 2 247），`n=50` 省 **714 条**。
`kSturmMinN = 49` ⇒ **n ≤ 16 / 50 以下的形状完全不执行这段 ⇒ n=15/16 是内建对照组**。

### 真机实测（`/mnt/workspace/bd20`，`test_exact n 1 12345 L 20`，NS=5，MED，两轮顺序对调）

| 形状 | vT 均值 | var_tb 均值 | 变化 |
|---|---|---|---|
| n=15 | 0.06335 | 0.06200 | −2.1 % ← **对照组（代码相同）** |
| n=16 | 0.06420 | 0.06400 | −0.3 % ← **对照组** |
| n=50 | 0.18320 | 0.17220 | **−6.00 %** |
| n=64 | 0.23420 | 0.22035 | **−5.91 %** |

两轮顺序对调后仍稳定（r1 vT→tb：−6.27/−6.14 %；r2 tb→vT：−5.73/−5.68 %）⇒ 不是顺序偏差。
`n=50/64` 两臂分布**完全不重叠**（vT 0.1825-0.1850 / 0.2330-0.2379 vs tb 0.1690-0.1729 / 0.2158-0.2221），判定级。

**折分：`val.py` 模型 +0.562（n=50）+0.549（n=64）= +1.11 分** ⇒ 面板预期 34.34 → 约 35.4。

### 正确性

hostsim `cmp12.py` 对 `pkg_vT`：**A=12/12 B=12/12，W 与 V 逐字节相同 12/12**，
`lam_err`/`orth` 与基线一致到打印位数。

### 已知风险

1. **只对 n ≥ 49 生效**（`kSturmMinN`），n=200/256 走另一条路径（`M1DN2Solve` / `D&C`），本条不碰。
2. `repeatTime = hf` 最大为 `n/2`：n=64 ⇒ 32，n=200 ⇒ 100。**repeat 的上限是 255**，且本段只在
   n ∈ [49, 64] 的 `M1DSturmScan` 里（n=200 不进这里）⇒ 安全。
3. `c64` 掩码恒 64 lane（`kSturmLanes`），与 `n` 无关 ⇒ 不存在 §3.1 那种「用 n 当步长」的对齐陷阱。
4. **未提交过平台**（本条写于测完之后、提交之前）。提交记录由 `recorder.py` 自动写进 `RESULT.md`。

### 结论

**已验证、可提交的第二候选**（若只想拿一半收益且最小化改动面）。实际推荐提交的是叠加版 `w610-pkgCT`。

<!-- VREC:AUTO -->

## 自动记录（勿手改，由 `work\w480\note.py` 生成）

- `linalg_eigh.cpp` md5 `-` (0 B)
- `op_host_linalg_eigh.cpp` md5 `-` (0 B)
- `linalg_eigh_tiling.h` md5 `-` (0 B)
- `tiling_key_linalg_eigh.h` md5 `-` (0 B)

- 底座 `w607-pkg_vT`（无法 diff）

### 真机提交

**未提交过**（`RESULT.md` 不存在）。

<!-- /VREC:AUTO -->
