# J1 · eigh kernel deflation/EPS 常量审计 vs LAPACK 参考

基准源（审计与实验同一源）：`/home/wzh/go/cannjudge/eigh/submit/code/op_kernel/linalg_eigh.cpp`
  md5 `936c99bc07bfcf0d9e929e7e260d529c`  166024 B  2026-10-20 09:42
  （`work/dstedc/sim/instantiate.cpp` 默认 `#include "../../../submit/code/op_kernel/linalg_eigh.cpp"`，
   即 CPU 仿真编译的就是此文件；safe128 变体 md5 `ac1924d7...`，其 EPS 常量与本文件逐值相同，仅行号偏移 -12）

参考源：`/home/wzh/go/cannjudge/eigh/work/lapack-src/{dsteqr.f,dlaed2.f,dlaed4.f,dlaed6.f,dlaev2.f,dlaed0.f,dstedc.f}`
  **缺失**：`dlamch.f`、`dlasq*.f`（该目录无此文件，`find eigh -iname '*dlamch*'` 仅命中 versions/ 下两个实验变体，
   → DLAMCH 参考值取 IEEE-754 定义值并在表中标注来源）

## 偏差表

| # | 常量/判据 | 位置（submit/code kernel） | 当前值 | LAPACK 参考值 | 偏差 | 影响路径 |
|---|---|---|---|---|---|---|
| D1 | `EPS_F`（分块 deflation 判据 A） | L561，用于 L581 `\|e_m\| ≤ sqrt(\|d_m\|)sqrt(\|d_{m+1}\|)·EPS_F` | `1.1102230246251565e-16f` = 2^-53 | dsteqr.f L213 `EPS = DLAMCH('E')` = **2^-52 = 2.220446049250313e-16** | **÷2（严格 2×）** | dsteqr 分块（dlaed0 叶节点 → M1DDsteqr）；决定三对角矩阵在何处分裂 |
| D2 | `EPS2F`（QL/QR 内 deflation 判据 B） | L562，用于 L603（QL）/ L663（QR）`\|e\|² ≤ EPS2F·\|d\|\|d±1\| + SAFMIN` | `1.2325951644078309e-32f` = 2^-106 | dsteqr.f L214 `EPS2 = EPS**2` = **2^-104 = 4.930380657631324e-32** | **÷4（严格 4×）** | QL/QR 迭代内的 deflation 分类 |
| D3 | `SAFMIN`（判据 B 的加性下溢项） | L563，L603/L663 | `1.1754944e-38f` = FLT_MIN (2^-126) | dsteqr.f L215 `SAFMIN = DLAMCH('S')` = 2^-1022 = 2.225e-308 (f64) | 域适配（非缺陷）：two-float 的 hi 分量是 f32，值域下界即 FLT_MIN | 仅防下溢，不改变判据量级 |
| D4 | ISCALE / ANORM / SSFMAX / SSFMIN / DLASCL 缩放段 | **缺失**（`awk 700-726 \| grep ANORM\|ISCALE` 无命中） | 无 | dsteqr.f L267–L290（`SSFMAX=SQRT(BIGNUM)/EPS2`、`SSFMIN=SQRT(SAFMIN)/EPS2`，ISCALE=0/1/2）+ L516–L527 回缩放 | **整段未实现** | 极端谱（大/小范数）下 LAPACK 会先缩放再迭代；本实现不做 ⇒ 溢出/下溢保护缺失（与 J2 的 nearmerge/clustered NaN 崩溃方向一致，未单独裁决） |
| D5 | `eps`（dlaed2 的 TOL） | L1828 `tf_mk(2.220446049250313e-16f)`；L1859 `tol = 8·eps·max(\|d_jmax\|,\|z_imax\|)` | 2^-52；TOL 系数 8 | dlaed2.f L315–316 `EPS=DLAMCH('Epsilon')`；`TOL = EIGHT*EPS*MAX(...)` | **无偏差** | dlaed2 主循环 deflation（L1911 `RHO·\|Z(nj)\| ≤ TOL`、L1922 `\|t·c·s\| ≤ TOL`） |
| D6 | `eps`（dlaed4 收敛判据） | L1057 `2.220446049250313e-16f`；判据 L1164/L1237/L1385/L1486 `\|w\| ≤ eps·erretm` | 2^-52；系数 1 | dlaed4.f L211 `EPS=DLAMCH('Epsilon')`；4 处 `IF(ABS(W).LE.EPS*ERRETM)` | **无偏差** | 世俗方程求根的迭代终止 |
| D7 | `eps`（dlaed6 收敛判据） | L727；L929 `tolr = 4·eps·erretm`；L934 `(ubd-lbd) ≤ 4·eps·\|tau\|` | 2^-52；系数 4 | dlaed6.f L247 `EPS=DLAMCH('Epsilon')`；L387–388 `ABS(F).LE.FOUR*EPS*ERRETM .OR. (UBD-LBD).LE.FOUR*EPS*ABS(TAU)` | **无偏差** | 3×3 世俗方程迭代 |
| D8 | `dlaev2` | L426（无 eps，纯 `sqrt(1+(ab/adf)²)` 形式） | — | dlaev2.f L165–L221 无 DLAMCH | **无偏差** | 2×2 子块闭式解 |
| D9 | dlasq 链（dlasq2/4/5/6） | **不存在**：`grep -nE 'dlasq\|Dlasq\|Dstedc\|Dlasd'` 全文件 0 命中 | — | LAPACK dstedc 的 D&C BZ 分支走 dlasq | **N/A**（实现路径不同） | 本实现 = dlaed0 → dsteqr 分支，不经过 dlasq ⇒ J1 中 dlasq 项无可对照常量 |

## 结论（J1）
- **唯一偏离 LAPACK 原值的 deflation/EPS 常量是 D1/D2（dsteqr 的 EPS_F/EPS2F，分别严格 2× / 4×）**；
  dlaed2 / dlaed4 / dlaed6 / dlaev2 的 eps 已全部等于 LAPACK `DLAMCH('E') = 2^-52` 原值。
- 另一处结构性差异是 D4（完全缺失 ISCALE 缩放段），但它不是"阈值常量"偏差。
- **D1/D2 在 two-float 算术下实际不生效**：two-float 可达精度约 3.55e-15 (2^-48)，
  比 EPS_F=1.11e-16 大 32 倍 ⇒ 判据 A/B 在收敛末期永远不会被满足（与 CHANGELOG 第 13 轮 C3 论证一致，
  该论证原标注"尚未做裁决实验"；本实例的 J3 就是该裁决实验，见 J3 结果）。
