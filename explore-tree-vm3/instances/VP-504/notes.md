# VP-504 notes（c2 残余 29 元素定位 + 修正草案）
- 怎么测的：`evidence/sim.py` 用 numpy 复刻 W20-V228 kernel 的 f32 语义（列 inf-范数均衡、Householder QR、按列 axpy 回代、反缩放、置 `solution[nk-1]=0`），
  判据 `|x-xg| > 1e-4 + 1e-4|xg|`，golden = `np.linalg.lstsq(f64)`；内积用「f32 乘积 + f64 精确和 + 一次 f32 舍入」模拟 kernel 的 `tsum_add`。
- J1：`n*k=3072` 两候选 n=512,k=6 与 n=384,k=8，m=1024、cond=1e2 时 bad=27–45（平台 29，同量级）；cond=1e3 爆到 550–640 ⇒ 平台 c2 有效 cond 接近 1e2。 坏元素行下标对均匀分布 KS p=0.38–0.90、末 10 行 0–2 个（期望 0.7–0.9）、后半行 0.47–0.61、行十分位 margin 无末行增长、列 chi2 多数 p>0.12 ⇒ **无「末 10 行/某一列」结构**。
- J3：单步残差校正 repair 14/break 13（净 −1）；回代改行主序(升序点积) repair 18/break 19（净 +1）；`dotdesc` 与现状 `axpy` 逐位相同 ⇒ 只改循环嵌套是 no-op。
- J4：两个候选都不推荐（净收益 0±1 元素/216，组合最好 1.4%），未改 `submit/`；剩余误差在 f32 噪声底（margin 1.0–3.7），只能靠匹配 golden 算法族（W23 H-A/H-B）。
- 坑：(1) `sim.py` 里 `backsub` 形参名与函数同名会 TypeError，已改 `bs_mode`；(2) `residual_map.json` 的 `bad_elems` 最初截断到 200，cond=1e3 的大规模 run 需放宽（已改 5000 并重跑）；
  (3) 本机 numpy 在 `/home/wzh/go/pylibs`，必须 `PYTHONPATH=/home/wzh/go/pylibs`；(4) W21 的 512×256×4×3 cond=1e3「1 个 bad」与本地 571 个不同量级，口径冲突已在 report.md 记录。
- 复现：`cd instances/VP-504/evidence && PYTHONPATH=/home/wzh/go/pylibs python3 sim.py --shapes 512x6,384x8 --m-mode m1024 --conds 1e2,1e3 --seeds 0,1,2 --variants axpy,refine,dotasc,dotasc+refine,dotdesc --out /tmp/y && python3 analysis.py`
