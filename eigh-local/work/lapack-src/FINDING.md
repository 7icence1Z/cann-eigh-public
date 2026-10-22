# ★★★ 决定性发现（2026-10-12 13:00）

## numpy.linalg.eigh = LAPACK dsyevd，内部按 SMLSIZ=25 分岔
| n 范围 | golden 路径 | 我方状态 |
|---|---|---|
| ≤25 | dsytrd + **dsteqr** + dorgtr | ✅ 100% 复刻（平台 4/12 Pass 验证） |
| ≥26 | dsytrd + **dstedc**（分治） + dorgtr | ❌ 未实现 |

## 证据
1. `scipy.eigh(driver='ev')`(=dsteqr) vs numpy 反号：n≤25 **0.0%** / n=26 **50.0%** / n=50 **53.5%**
2. 我方 dsteqr 复刻 vs `driver='ev'`：**n=15/24/25/26/32/50 全程 0.0%** ⇒ 我方实现正确
3. `driver='evd'`(=dstedc) vs numpy：**n=24/26/50/64 全程 0.0%** ⇒ 坐实
4. 精度无关：bits=53(f64) 在 n=50 反号仍 53.5%（λ 差 1.9e-14）
5. 符号规范无关：numpy 输出对 max-abs+/first-nonzero+/sum+ 三规范满足率均 ~50%（随机）

## ⇒ 结论
Pass n>24 的 4 case（tc1/tc4/tc7/tc10）必须复刻 dstedc 符号轨迹。
工程规模：dstedc 家族 ~3200 行 Fortran（源码已落盘本目录）。
