# dc_fp32 —— fp32 分治（Cuppen D&C）精度验证工具箱

配套文档：`..\..\research\W571y_DC_FP32.md`（所有结论、表与口径都在那里）。

全部脚本只依赖 numpy + scipy，直接 `py -3 <script>` 跑；每一步都会打印一张表，不写任何文件。
唯一的外部依赖是 `exp_d` 的 `--exe`（可选），指向一个用 gfortran 编出来的真 netlib 单精度 SLAED4 驱动。

## 文件

| 文件 | 作用 |
|---|---|
| `dc32lib.py` | 库：judge 同款数据生成（5 族）、fp32/fp64 双精度 Cuppen 分治复刻（`smlsiz`/`TOL`/`maxit`/`qr` 全可调）、久期方程求解器、三项判据占用率 |
| `exp_a_fp32_dc.py` | 实验 A：fp64 基线 / 真 LAPACK `ssyevd` / fp32 D&C 复刻 三条通路的最大判据占用率 |
| `exp_b_smlsiz.py` | 实验 B：`SMLSIZ ∈ {8,16,25,32,64}` 对精度、节点数、迭代数、flop 的影响 |
| `exp_c_tol_alpha.py` | 实验 C：收缩阈值 `TOL = 8·eps·max(|D|,|Z|)` 里的 eps 取 eps64 / eps32，量 α=K/N 与过度/不足收缩 |
| `exp_d_secular_fp32.py` | 实验 D：fp32 久期方程（`dlaed4`）收敛性；`--exe` 时驱动真 netlib `SLAED4` 对拍，`--stress` 加 8 个人造病态节点 |
| `exp_e_dc_vs_sturm.py` | 实验 E：n=256 时 fp32 D&C vs fp32 Sturm 二分+反迭代（R=8 / `--extra` R=24） |
| `exp_f_rq_refine.py` | 实验 F（附加）：一步 Rayleigh 商精修（高精度累加点积）能把判据 1 的占用率压几个数量级 |

## 常用命令

```powershell
py -3 exp_a_fp32_dc.py --seeds 200                      # 6 n x 5 族，约 5 min
py -3 exp_a_fp32_dc.py --n 256 --family laplacian --seeds 20
py -3 exp_b_smlsiz.py --seeds 10 --n 256
py -3 exp_c_tol_alpha.py --n 256 --seeds 10
py -3 exp_d_secular_fp32.py --seeds 2 --stress --exe "$env:TEMP\w571y_dc\fp32sec\secdrv2.exe"
py -3 exp_e_dc_vs_sturm.py --n 256 --seeds 1 --extra
py -3 exp_f_rq_refine.py --seeds 5
```

## 口径

- `o1 = |Δλ| / (1e-4 + 1e-4·|λ_ref|)` 的最大值；`o2 = ‖VᵀV−I‖_F / 1e-4`；`o3 = ‖A−VΛVᵀ‖_F/‖A‖_F / 1e-4`。
  `o > 1` 即该判据挂。
- 参考特征值 `Wref = eigvalsh(A_eff)` 在 **fp64** 里算，`A_eff` 是**写回 fp32** 的对称矩阵
  —— 与 `tools/hostsim/judge.py:76-89` 完全一致，所以 fp32 输入的舍入不计入成绩。
- `DCOpts(prec=...)` 控制内部算术（`F32`/`F64`）；`Q_dtype` 随之（`full_solve` 里给）。
  `dc_eigh_tridiag` 只解三对角，`full_solve` 才做三对角化 + 回代。
