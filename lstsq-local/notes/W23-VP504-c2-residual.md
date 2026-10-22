# W23 · VP-504 · c2 的 29 个残余元素定位 + 修正草案（零额度）

**结论：假设证伪（result.json verdict=FAIL）。29 个残余元素没有「末 10 行 / 某一列」结构，两个候选修正都无效。**

- 复刻：`instances/VP-504/evidence/sim.py`（numpy 复刻 V228 的 f32 语义：列 inf-范数均衡 + Householder QR + 按列 axpy 回代 + 反缩放 + 置 nk-1=0）。
- J1：n*k=3072 两候选（512×6、384×8），m=1024、cond=1e2 ⇒ bad=27–45（不含 nk-1 = 27–44），与平台 29 同量级；cond=1e3 ⇒ 550–640（平台有效 cond 更接近 1e2）。
- J2：坏元素行下标对 Uniform 的 KS p=0.38–0.90；末 10 行 0–2 个（期望 0.7–0.9）；后半行 0.47–0.61；行十分位 mean margin 0.08–0.15 无末行增长；列 chi2 多数 p>0.12（单次 p=0.007 不跨 seed 重现）⇒ 无结构。
- J3：单步残差校正 `y += R^{-1}(C-Ry)` repair 14 / break 13（净 −1）；回代改行主序（行内升序点积）repair 18 / break 19（净 +1）；`dotdesc` 与 axpy **逐位相同** ⇒ 只换循环嵌套顺序是 no-op。
- J4：两个候选都不推荐（组合最好 216→213，1.4%），预期对 29 个元素补 0–1 个；bad margin 全在 1.00–3.70（f32 噪声底）⇒ 只能靠匹配 golden 算法族/累加顺序（W23 H-A/H-B），别再加精度。未改 `submit/`。
- 与 W21 冲突需记录：W21 的 `512×256×4×3 cond=1e3` 只报 1 个 bad（i=n-7），本地同 n=512/cond=1e3 得 571 个 ⇒ 两者口径（golden/生成器）不一致，n=1 的"末行"观察不构成结构证据。
- 产物：`verimode3/instances/VP-504/{result.json,notes.md,evidence/}`（sim.py / analysis.py / residual_map.json 90 runs / structure_stats.json / report.md / 5 份 log）。
