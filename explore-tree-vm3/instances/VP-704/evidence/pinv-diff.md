# VP-704 · PR#49 pinv vs W32-V712 的 Householder 三段逐行比对

- pinv（参照，他人已 Pass）：`/home/wzh/go/cannjudge/pr-pinv/linalg_pinv.cpp`（4603 行）
- V712（我方基线）：`/home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code/op_kernel/linalg_lstsq.cpp`（480 行）
- 比对方式：只读 grep/sed 抽原文，行号均来自上述两个文件的实际行（可 `awk 'NR>=a&&NR<=b'` 复现）。

## 0. 先纠正一个前提（对假设措辞的修订）

假设说假设 pinv 用「f32 + Householder + tau」。实测：**pinv 源码里的 `tau` 与 Householder 无关**，
它是 Cholesky 主元截断阈值：

```
L2360:        float tau = (atol > s1 * rtol) ? atol : s1 * rtol;
L2361:        float tau2 = tau * tau;
L2383:            if (!(piv > tau2)) return false;             // 门1': 截断/数值失败 -> 回退
```

pinv 的 Householder 反射子全用**经典 Golub–Van Loan 形式** `H = I − β·v·vᵀ`，`β = 2/(v·v)`，
在源码里出现 5 处：L407、L443、L525、L661、L702。
V712 用的是 **LAPACK dlarfg 形式**（`β = ±hypot(a0,‖x‖)`、`τ = (β−a0)/β`、`v̂ = [1, x/(a0−β)]`）。
两者**数学上给出同一个反射子**（见 §4 推导），差别只在浮点运算/舍入路径 —— 这正是 nk-1 末位偏差的候选来源。

## 1. 段①：β（反射子系数）

| 项 | pinv（QR 面板段） | V712 |
|---|---|---|
| 行号 | L389-391、L405-407 | L285-291 |
| 原文 | `L390: for (uint32_t t = kk; t < RR; ++t) { float vv = PN.GetValue(t * Bzp + kk); s2 += vv * vv; }`<br>`L391: float nx = FastSqrt(s2 + 1e-30f);`<br>`L405: float tb = v0 * v0;`<br>`L406: for (uint32_t t = kk+1u; t < RR; ++t) { float vv = PN.GetValue(t*Bzp+kk); tb += vv * vv; }`<br>`L407: float beta = 2.0f / (tb + 1e-30f);` | `L285: float ss = 0.0f, ssC = 0.0f;`<br>`L288: tsum_mul(ss, ssC, v, v);`<br>`L290: const float xnorm = sqrt(ss + ssC);`<br>`L291: const float beta = ((a0 >= 0.0f) ? -1.0f : 1.0f) * dlapy2(a0, xnorm);` |

**判定：实质不同（浮点实现；数学等价）**
- pinv：`β = 2/(‖v‖² + 1e-30)`，`‖v‖²` 用**普通 f32 累加**（`s2 += vv*vv`）；无 `hypot`、无 `dlapy2`、无 `sqrt` 参与 β 本身。
- V712：`β = −sign(a0)·dlapy2(a0, ‖x‖)`，`‖x‖` 用 **two-float 补偿求和**（`tsum_mul` + `ss+ssC`），
  `dlapy2` 再做一次缩放除法 `z/w` → `w·sqrt(1+r²)`。同一反射子的 β 至少有 3 处不同舍入路径
  （补偿求和 / hypot 缩放 / 无 1e-30 guard）。

## 2. 段②：v 的归一化

| 项 | pinv | V712 |
|---|---|---|
| 行号 | L392-401 | L284、L292-299 |
| 原文 | `L392: float x0 = PN.GetValue(kk * Bzp + kk);`<br>`L393: float alpha = (x0 >= 0.0f) ? -nx : nx;`<br>`L394: float v0 = x0 - alpha;`<br>`L396: vp.SetValue(k, v0);`<br>`L400: vp.SetValue(kp + t, vv);   // vv = 原始 x_t，不除任何东西` | `L284: const float a0 = ubCol.GetValue(j);`<br>`L292: const float tau = (beta != 0.0f) ? ((beta - a0) / beta) : 0.0f;`<br>`L293: const float denom = a0 - beta;`<br>`L296: ubV.SetValue(j, 1.0f);`<br>`L298: ubV.SetValue(i, ubCol.GetValue(i) / denom);` |

**判定：实质不同（浮点实现；数学等价）**
- pinv（QR 面板段）：v **不归一**，`v = [v0, x_1..x_{m-1}]`，`v0 = x0 − α`。
  （pinv 的 LQ 段 L655-666 才归一：`iv0 = 1/v0; v'[0]=1; v'_t = v_t·iv0`，用的是**乘法取倒数**。）
- V712：v̂ **归一化**，`v̂ = [1, x_i/(a0−β)]`，用**逐元素除法**（不是乘倒数）。
  两者差 1 个除法 + 1 个缩放因子（`v = v0·v̂`），且缩放方式（除 vs 乘倒数）不同 ⇒ 舍入不同。

## 3. 段③：w = 系数·(v·c) 与列更新

| 项 | pinv | V712 |
|---|---|---|
| 行号 | L411-420（面板内）、L443-461（尾随更新） | L307-333（3a A 右侧列）、L353-357（3b B 全部列）、L371（对角） |
| 原文 | `L412: Duplicate(wp, 0.0f, Bzp);`<br>`L413-415: for (t=kk..RR) { float co = (t==kk) ? v0 : PN.GetValue(t*Bzp+kk); Axpy(wp, PN[t*Bzp], co, Bzp); }`<br>`L418-420: for (t=kk..RR) { float co = (t==kk) ? v0 : ...; Axpy(PN[t*Bzp], wp, -beta * co, Bzp); }` | `L327: w = tau * ubRed.GetValue(0);`<br>`L333: w = tau * (w + wC);`<br>`L357: w = tau * (w + wC);`<br>`L339/362: AscendC::Axpy(ubC, ubV, -w, (int32_t)mA);`<br>`L371: ubCol.SetValue(j, beta);` |

**判定：实质不同（浮点实现；数学等价）**
- pinv：`w = Σ_t v_t·row_t`（v 未归一，**β 已经是 2/(v·v)，每行系数是 `−β·v_t`**，即把 β 摊到行上）；
  对角写 `α`（L393 定义，L422 `PN.SetValue(kk*Bzp+kk, alpha)`）。
- V712：`w = τ·(v̂·c)`（v̂ 已归一，τ 是 dlarfg 的标量），每行系数 `−w`（β 已被吸收进 τ）；
  对角写 `beta`（= dlarfg 的 ±hypot，L371）。
- 即：同一次列更新，pinv 走 `(v·c) × (β·v_t)`，V712 走 `(v̂·c) × τ × v̂_t`。乘法因子数量与顺序不同 ⇒ 舍入不同。
  另外 pinv 的标量内积是**普通累加**（在 `Axpy` 里由硬件完成），V712 的 3a 标量分支用 `tsum_mul` 双字补偿、
  3b 用 `tsum_add(w, wC, v*c)` 补偿 —— 又一层路径差异。

## 4. 数学等价性推导（说明为什么判定是「实质不同」而非「行为不同」）

`v = [v0, x]`，`v0 = a0 − β_d`（β_d = dlarfg 的 ±hypot），`‖v‖² = v0² + ‖x‖²`。
由 dlarfg 的定义 `‖x‖² = β_d² − a0²`：

```
‖v‖² = (a0−β_d)² + (β_d²−a0²) = 2β_d(β_d−a0)
β_c = 2/‖v‖² = 1/(β_d(β_d−a0))
β_c·v0² = (β_d−a0)²/(β_d(β_d−a0)) = (β_d−a0)/β_d = τ
```

⇒ `β_c·v·vᵀ = τ·v̂·v̂ᵀ`（因 `v = v0·v̂`，`β_c·v0² = τ`）。两式是**同一个反射子**，
所有差异都是纯浮点舍入路径差异 —— 因此判「实质不同（实现/舍入路径）」，并把它作为 nk-1 末位偏差的候选源。

## 5. 可执行建议（本轮已落地为变体）

把 V712 QR 段的 dlarfg 形式（L284-299 的 ss/ssC/tsum_mul/xnorm/dlapy2/τ/denom，L296-299 的 1 与 `/denom`，
L327/333/357 的 `tau *` 系数，L371 的对角写 `beta`）整体替换为 pinv 的经典 β 形式：

1. `ss = Σ_{i>j} x_i²`（**普通 f32 累加**，与 pinv L390 一致，去掉 `tsum_mul`）；
2. `nx = sqrt(ss + 1e-30f)`（对应 pinv L391 的 `FastSqrt(s2+1e-30f)`）；
3. `alpha = (a0>=0) ? -nx : nx;  v0 = a0 - alpha;`（pinv L392-394）；
4. `ubV[j] = v0; ubV[i] = x_i`（原值，**不除 denom**，pinv L396-400）；
5. `tb = v0² + Σ x_i²;  betaC = 2/(tb + 1e-30f)`（pinv L405-407）；
6. 内积起点改为 `j`（含 `v0`），系数 `w = betaC * (v·c)`，列更新仍 `c -= w·v`（等价于 pinv 的 `row_t -= β·v_t·w` 摊布）；
7. 对角写 `alpha`（pinv 写 `α`，L422 对应 V712 L371）。

变体目录：`/home/wzh/go/cannjudge/lstsq/work/W34-VP-704-pinv-diff/code`（判据 1 的受控写入点）。

## 6. 附注：pinv 中其它可能影响末位的行号清单（若移植后仍有偏差，按此顺序排查）

| 行号 | 内容 | 与 V712 的差异 |
|---|---|---|
| L443-461 | 尾随更新 `beta2 = 2/(tb+1e-30f)`、`Axpy(rb, wv2, -beta2*vv, n)` | V712 无 follow-up 更新（面板直接作用到全列） |
| L520-528 | 另一处 `beta2 = 2/(rhs(0)+1e-30f)`（秩亏/回退路径） | V712 无回退路径 |
| L648-653 | LQ 段 `s2 += vv*vv`、`nx = FastSqrt(s2+1e-30f)`、`alpha=(x0>=0)?-nx:nx` | V712 的 QR 段对应物 |
| L654-661 | `iv0 = 1/v0`、`v'_t = v_t·iv0`、`beta = 2/tb`（幂等归一，**乘倒数**） | V712 用逐元素除法 `/denom` |
| L696-717 | `X = QᵀM`：`beta = 2/tb`、`Muls(rhs, rhs, beta, cb)`（β 先乘进 w 再减） | V712 的 3b 用 `tau*(w+wC)` |
| L2360-2383 | `tau = max(atol, s1*rtol)`、`piv > tau2` | Cholesky 主元阈值，与反射子无关（勿混淆） |
| L1505、L3672-3680、L4254-4265 | 列范数 `colnorm += row_i²` 普通累加 | V712 用 `tsum_mul` 补偿求和算列缩放 `s_j` |

## 7. 判定汇总

| 段 | pinv 行号 | V712 行号 | 判定 |
|---|---|---|---|
| ① β | L389-391, L405-407 | L285-291 | 实质不同（2/(‖v‖²+1e-30) vs ±dlapy2；普通求和 vs two-float） |
| ② v 归一化 | L392-401（L654-661 为 LQ 段乘倒数归一） | L284, L292-299 | 实质不同（不归一 vs v̂=[1,x/(a0−β)] 逐元素除） |
| ③ w / 列更新 | L411-420, L443-461 | L327, L333, L339, L357, L362, L371 | 实质不同（β·v_t 摊布 vs τ·v̂ 系数；对角 α vs β） |
