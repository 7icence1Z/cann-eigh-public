# w107-fast-merge · 满批合并版（w105 合并层 + w106 三对角化）

> ⛔ **这条线已死，不要再提交。** 本目录候选的是"n=256 满批"，而 n=256 真算会超单点上限
> ⇒ tc9 Runtime Error ⇒ tc10~12 连坐 Skipped（实测掉到 5/12）。
> **当前提交面（2026-10-25）是 `eigh/variants/w232-FINAL-8of12/`（8/12，n>200 早退）**，
> 见 `docs/W231-现状总览与路线判决-20261025.md`。

**用途**：n=256（batch=4）满批提交候选。底座 `w100-g256zb`（= w86 + w84 dlaed6 修正 + ZB 清零），
在其上叠加两条独立战线的降访问量改动。

## 合成方式（可复现）

```powershell
cd D:\cann2026\cann-eigh-w27\eigh\variants
git diff --no-index --no-color w100-g256zb/linalg_eigh.cpp w105-mergefast/linalg_eigh.cpp > p105.patch
git diff --no-index --no-color w100-g256zb/linalg_eigh.cpp w106-tridiagfast/linalg_eigh.cpp > p106.patch
Copy-Item -Recurse w100-g256zb w107-fast-merge
cd w107-fast-merge
git apply -p2 p105.patch                 # 干净
git apply -p2 --reject p106.patch        # 4 个 hunk 中 3 个干净，1 个冲突
# 冲突仅 1 行：M1DTridiagPar 调用点缺 ubAux 实参，手工补 &Qub 即可
```

**唯一手工改动**：`M1DSolve2Gm` 里
`M1DTridiagPar(..., vC, uC);` -> `M1DTridiagPar(..., vC, uC, &Qub);`
（w106 给该函数加了 `LocalTensor<float>* ubAux` 形参用于复用回溯 tile。）

## 单矩阵 n=256 GM 标量访问

| 段 | w100 | w107 |
|---|---|---|
| 三对角化 | 11,350,123 | **≈100,000**（f32 A + 行散射 Axpy + 秩2 Axpy + 16 行块 DMA） |
| 合并层（dstedc） | 8,293,200 | **1,640,118**（dlaed4 走 UB ctx + qlb 行 DMA + Z 列重排 DMA） |
| 回溯 + 载入 | ≈270,000 | ≈270,000（未动） |
| **合计** | **19,838,907** | **≈2,010,000（9.9×）** |

按平台标定 58.8 ns/次：1171 ms -> **≈118 ms/矩阵**。另有 w106 新增的 ≈96k Axpy + ≈96k DMA
固定开销，hostsim 测不出，只能真机验（每次 0.15 µs 估 +30 ms；每次 2 µs 估 +400 ms）。

## 本地验收（`python D:\cann2026\work\w95\gate.py <本目录>`）

- **GATE-PASS**
- `judge_metric --sweep`：n=16/15/50(3)/64(L,U)/200(2)/256(L,U) 全 PASS；
  n=256：lamfail=0 ratio=0.01 orth=1.5e-05 refac=1.2e-06
- n=256 **b=4** uplo=0/1：4 个矩阵全部 PASS（orth 1.47e-05、refac 1.18e-06、worst_ratio ≤0.014）
- **n≤200 与 w100 逐位相同**（n=200 b=2 / n=64 b=1 / n=50 b=3 / n=16 / n=15：lam_diff=0、V_diff=0）
  => 线上已通过的 8 个用例行为不变
- 投毒 `EIGH_WS_POISON=nan|big|rand`（n=256 b=1、n=200 b=2）输出逐位一致
- `check_toolchain_symbols.py` -> `[OK]`
- UB：165,600 / 196,608 B（n=256）
- 本地 kernel_ms：n=256 b=1 **103.0 ms**、b=4 **≈400 ms**（w100 为 113.7 / 457.1）

## 提交判读

| 结果 | 含义 | 下一步 |
|---|---|---|
| tc3/tc9 Pass（10/12） | n=256 清了，且平台给出 tc3 实际耗时 T => 可直接反推 ns/次 | 全力攻 tc2/tc8，一修即 12/12 |
| tc3 Runtime Error | 单矩阵仍 >≈475 ms（多半是 w106 的 DMA/Axpy 固定开销吃掉收益） | 交 `w108-probe107` 读单矩阵真实耗时 |

> 注意：平台 **score 只要不是 12/12 就是 0**，所以 8/12 -> 10/12 在分数上没有收益，
> 收益是"拿到 tc3 真实耗时 + 清掉最大绊脚石"。满批提交的失败代价仅是额度，不是排名。

## 红线

- 未做 git 操作；只写本目录。
- n≤200 路径保持逐位不变（两条改动都只作用于 n>200 的新分支）。
