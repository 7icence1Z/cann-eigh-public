# 评审意见：dstedc 复刻路线（可行，但先做符号等价性验证）

## 总判断
**路线可行，且工作量比"全量 dstedc"预想的小。** 符号只由 D&C 的合并步骤（dlaed1→dlaed2/dlaed3）中 z 向量的符号决定，不依赖 two-float 的逐位舍入。建议先用 Python float64 完成复刻，达到 0% 反号率，再决定是否做 kernel 化。以下数据来自经验判断，请以源码逐行核对为准。

## 1. 最小实现范围与依赖树
（以下调用关系需对照 Reference-LAPACK 源码确认）

```
dstedc(compz='I')
 ├─ n ≤ 25 : dsteqr（已有）
 └─ n ≥ 26 : 缩放(可能跳过，见下) → dlaed0
        ├─ 叶子: dsteqr(compz='I')（已有）
        └─ 逐层合并: dlaed1
              ├─ dlaed2 : 去偏(deflation) + dlaev2 旋转 + dlamrg 排序
              ├─ dlaed3 : 对每个根调 dlaed4
              │     ├─ dlaed4 → dlaed5（2极点）/ dlaed6（3项）
              │     └─ Gu-Eisenstat 重算 ẑ，求特征向量 W = ẑ/(d-λ) 归一化
              └─ dgemm : Q = blkdiag(Q1,Q2) · G · S
```

需要核对的要点：
- **dlaed7/dlaed8** 不一定在 compz='I' 路径上，需确认后再决定是否跳过。
- **dlaed9** 在当前 LAPACK 的 dlaed3 中一般不被调用，同样需核对。
- **切分点** 不要假设为 n/2。dlaed0 通过 SUBPBS 循环决定叶子划分，必须逐行对齐。
- **dlaed0 的对角修正**：切点处要做 `d[m-1] -= |e[m-1]|`、`d[m] -= |e[m-1]|`。
- **dlaed1 的 rho 符号**：确认 z = [Q1 末行, sign(ρ)·Q2 首行] 的写法。
- **dstedc 的缩放**：确认是仅在范数越界时缩放，还是总是缩放。缩放不改变符号，但会改变舍入。

## 2. 符号轨迹的可复刻性
- 决定列符号的核心是 dlaed3 中的 **ẑ 符号取 sign(z_i)**，于是特征向量 x ∝ ẑ_i/(d_i-λ)，符号由原始 z 决定。
- z 的符号来源：叶子的 dsteqr 符号（已完全匹配），以及 dlaed2 中 Givens 旋转对 z 的作用。旋转约定与 dlaev2 一致，可直接复用已有代码。
- **对精度的敏感性**：符号只在两种情况翻转：(a) |z_i| 接近 0；(b) deflation 容差判断在临界处翻转（容差为 8·eps·max(|d|,|z|)）。因此 float64 足够。two-float 只影响数值，不影响符号，除非遇到近似并列特征值。
- 与之前结论不矛盾：之前 bits=53 仍 53.5% 反号，是因为走的是 dsteqr 路径，不是 dstedc。

## 3. 工作量与风险
- **Python 复刻**：约 400–600 行，2–3 天。递归可展开为自底向上的迭代。
- **Ascend C kernel 化**：约 1500 行以上，1–2 周。难点是 dlaed4 的迭代收敛需要固定迭代次数；dlamrg 与 deflation 的分支需要 AIV 可表达的写法。
- **主要风险**：
  1. 并列或近似并列的特征值导致 deflation 分支不一致（测试集可能包含此类情况）。
  2. 切分点与 SUBPBS 不一致，会导致符号整体错误，且很难肉眼定位。
  3. dlaed4 的根求解若与 LAPACK 收敛路径不同，可能给出不同的 ẑ 符号（通常不会，但需验证）。

## 4. 替代方案
- **只做单层合并（n≤50）**：可覆盖 n=26–50 的 case，但 n=64 需要两层，递归代码无法省掉，节省有限。
- **只复刻符号规则**：先用任意精确方法算出特征向量，再按 dstedc 的符号规则翻号。这需要顶层 z 向量，实质上仍需完整流水线，不省事。
- **结论**：不建议走捷径，直接按源码复刻。

## 5. 验证方法（零额度，本地）
- **唯一判据**：与 `np.linalg.eigh` 逐列反号率 = 0。
- 分层验证：
  1. 对每个 dlaed1 合并单元，与 `scipy.linalg.eigh_tridiagonal` 的 `driver='evd'` 对比特征值，并检验 Q 的正交性和重构误差。
  2. 整体用 n ∈ {26, 32, 50, 64, 100, 200} 的随机矩阵，覆盖：带零次对角（e 含 0 触发 split）、多重特征值、近似并列、全相同对角。
- 通过标准：所有 n 上反号率 0.0%，且 λ 差 < 1e-13。

## 代码骨架（Python）
```python
import numpy as np
SMLSIZ = 25

def dstedc_I(d, e):
    """返回 (lam, Z)，compz='I'。对应 LAPACK dstedc。"""
    n = len(d)
    if n <= SMLSIZ:
        return dsteqr_I(d, e)            # 已有，零偏差
    # TODO: 缩放判断（核对 dstedc 源码）
    d = d.copy(); e = e.copy()
    # TODO: 切分点列表，严格对齐 dlaed0 的 SUBPBS 循环
    splits = dlaed0_split_points(n)     # [(lo, hi, cut), ...]
    blocks = []
    for lo, hi in leaves(splits):
        # 切点处对角修正（dlaed0）
        lam_b, Q_b = dsteqr_I(d[lo:hi], e[lo:hi-1])
        blocks.append((lam_b, Q_b))
    # 自底向上合并
    while len(blocks) > 1:
        blocks = merge_pairs(blocks, e, splits)  # 内部调用 dlaed1
    return blocks[0]

def dlaed1(d1, Q1, d2, Q2, rho):
    # z = [Q1[-1,:], sign(rho) * Q2[0,:]]   # TODO: 核对 rho 符号约定
    # dlaed2: deflation + dlaev2 旋转 + dlamrg 排序 → K, dk, zk, G
    # dlaed3: 对 j<K 求 λ_j = dlaed4(j, dk, zk, rho)
    #         ẑ_i = sign(z_i) * sqrt(|Π(λ_j-d_i)/(ρ Π_{j≠i}(d_j-d_i))|)   (Gu-Eisenstat)
    #         W[:, j] = ẑ / (dk - λ_j)，归一化
    # 返回 lam（已排序）, Q = blkdiag(Q1,Q2) @ G @ S
    raise NotImplementedError

def dlaed4(j, dk, zk, rho):
    # secular 方程求根，固定迭代次数；对应 dlaed4/5/6
    raise NotImplementedError
```

**建议执行顺序**：先实现 `dlaed1`（单层合并）并在 n=26–50 上验证反号率；通过后扩展到多层递归；全部通过后再考虑 kernel 化。在 Python 层未达到 0% 反号率之前，不进入 Ascend C 开发。
