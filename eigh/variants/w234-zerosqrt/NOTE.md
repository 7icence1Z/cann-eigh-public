# w234-zerosqrt：恢复 `tf_sqrt` 精确零保护（w180-lapy2 已有、8/12 基线回退时丢失）

## 一句话

`tf_sqrt(0)` 会算 `0/0 = NaN`；三对角化在 `tf_sqrt` **之后**才判 `nrm.hi == 0`
（`M1DTridiag` L2457 / `M1DTridiagPar` L2373），所以零列跳不过去、NaN 整例扩散。
本变体 = `w232-FINAL-8of12` **逐字节 + 3 行**，正数路径逐位不变。

## 改法（唯一差异）

```cpp
__aicore__ inline TwoFloat tf_sqrt(TwoFloat a) {
    TwoFloat r;
    // [w234] 精确零必须直接返回 0：否则 y0=sqrt(0)=0 后 num/y0 = 0/0 = NaN。
    //   修复来源 = w180-lapy2 L318-320（w103->w111 的修法，w216/w232 回退时丢失）。
    if (a.hi == 0.0f && a.lo == 0.0f) { TwoFloat z; z.hi = 0.0f; z.lo = 0.0f; return z; }
    const float y0 = SqrtScalar(a.hi);
```

生成脚本 `work/w95/mk_zerosqrt.py`（从 `w232-FINAL-8of12` 拷贝 + 一处替换）。

## 实测（`work/w95/fin.py`，非有限 = 硬失败）

| 族 | w232 | w234 |
|---|---|---|
| zero / eye | 100% NaN（λ、V 全 NaN） | **0 非有限、0% 错、λ 精确** |
| blockdiag | 100% NaN | 有限；错 0.59~5.47% |
| ones（n=16/50） | 100% NaN | 有限；错 89%/98%（全 1 矩阵谱全等） |
| ones（n=64/200）、rank1、clust8 | 100% NaN | **仍 NaN** |

## 剩下的 NaN（第二、三处零除，已逐段定位）

`work/w95/zfin.py`（落盘 D&C 的 (d,e) 与 Z）：

| 族 | kSmlsiz=25（两层合并） | kSmlsiz=256（单叶片） |
|---|---|---|
| ones | (d,e) 有限、Z 全 NaN | Z 仍 NaN（384/4096）⇒ **叶片 `M1DDsteqr` 内零除** |
| clust8 / blockdiag | Z NaN | **Z 全有限 ⇒ 合并段（dlaed2/dlaed3）零除** |

⇒ 本次只消掉 `tf_sqrt` 这一处；剩下的**不许用"NaN 清零"掩盖**，要按段定位。

## 与 12/12 的关系（老实说）

题目 12 个用例没有零行零列（8 个已过用例本来就 100% 正确，说明它们不出 NaN），
所以本变体**不改变 8/12**；价值是消掉一类"输入退化就整例崩"的风险，且零成本（n=200 用时不变）。

## 自查

`presubmit.py`（新版门禁）：devcheck PASS / suite PASS / guard PASS；
本地题面判据 10/12、平台代理 8/12（与 w232 完全一致）。
