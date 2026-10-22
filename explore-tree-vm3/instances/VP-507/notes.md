# VP-507 · g07-colff（A 列更新 two-float 补偿）— 笔记

**改法**：底 = W20-V228（kernel md5 9bc6c9bb…）。① 删掉 `ubSol.SetValue(mN*mK-1u, 0.0f);`（1 行，diff_J1_only.patch）；② 在 QR 3a 段（A 右侧列）把 `c -= v_i*w` 换成 Dekker two-product（split=4097）+ two-sum 简化 `c = (c - p_hi) - p_lo`，w 的 split 提到 i 循环外；3b（B 列）逐字不动。产物 `work/W23-V507-colff/code`。

**结论（verdict=FAIL，假设被证伪）**：两个规定 shape 都 PASS（margin 0.047 / 0.129，bad_sol=0），但逐元素比对不过 J4 —— 128x64 上 nk-1 降 66%（0.00426→0.00144）却有 107/255 个非 nk-1 元素变大；192x96 上 nk-1 反而升 49%（0.00358→0.00533），150/383 变大。高 cond 对照更硬：192x96 cond=1e4 从 PASS(0.359) 直接变 FAIL(7.158)，新超标元素 x[84][2] ratio 0.344→7.158；同 shape cond=1e3 又反向改善(1.343→0.276) ⇒ 舍入相位重排，非系统精度提升。

**坑**：(1) 补偿只在单次 `c -= v*w` 内有效，每列结束仍 f32 写回/读回 GM，跨列误差被 f32 存储重新量化（~0.5 ulp(|c|)，与 |p| 同量级），理论上界本就很低；反射器 v 仍由 f32 的 ubCol/vtv 构造，未触及。VP-502 的 f_Rf64 降 96.6% 是因为 A 更新+对角+回代整条链都是 f64。(2) 任务书的 4.07e-4 是 VP-502 的 18 case **相对误差均值**，本 harness 默认 seed/cond=100 下 nk-1 相对误差只有 ~4e-7、|x[nk-1]|≈53，前提在这两个 shape 上未复现。(3) 任务书的 3a 行号 L216-237 已过时，实际在 L256-275（置 0 在 L335-338）。(4) harness 不落 solution，J4 必须给 /tmp 副本打 --dump 补丁（patch_cpu_sim_dump.py，锚点与 L-07 同）。(5) -O0 编译，Dekker split 不会被优化掉。

**复现**：
```
bash tools/build_variant.sh .../W23-V507-colff/code VP-507 --build-only
bash tools/build_variant.sh .../W23-V507-colff/code VP-507 --m=128 --n=64 --k=4 --batch=1 --cores=1
python3 instances/VP-507/evidence/patch_cpu_sim_dump.py   # 打补丁到 /tmp 副本
bash /tmp/vm3-VP-507-dump/run_all.sh                      # 三版本×两 shape 落 dump
python3 instances/VP-507/evidence/analyze_dump.py         # 逐元素 + margin 表
```
