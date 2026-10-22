# VP-205 · V78-reorth（Householder 两遍投影）验证笔记

- 结论：**FAIL**（J3/J4/J5 不满足）；根因是**数学层面**——`H = I − 2 v̂ v̂ᵀ` 是对合 `H² = I`，第二遍用同一 `v̂` 且按指令用更新后的 `ubC` 重算 `w2`，得到 `w2 = −w1`，于是列被原样退回，等于把第一遍撤销。
- 改法（严格照任务书）：`work/W16-V70-normV/code` → `work/W17-V78-reorth/code`，只在 3a（A 右侧列，原 L229 后）与 3b（B 全部列，原 L250 后）各插入一段 `w2` 重算+更新+回写，共 +30 行 / −0 行，diff 唯一命中 `op_kernel/linalg_lstsq.cpp`。
- 实测：32x16x4 b4c4 → V78 `bad_sol=256/256, bad_res=16` vs V70 `0/0`；128x64 b1 → 256/256 vs 0；256x128 b1 → 512/512 vs 0；c11 代理（200x200x4 b3）→ 2400/2400 vs 0。全部「变体全错、基线全对」。
- 时间：attempt=1 相对 V70 为 1.26x / 1.29x / 1.55x / 1.69x（预期 ~1.8x；因只有投影段加倍，比例随 shape 增大趋近 1.8x）。c11 代理 202.2s > 150s ⇒ 按 J5 标 RISK、建议不提交。
- 坑 1：`build_variant.sh` 的日志重定向必须写绝对/正确前缀，`$EV/$log` 与 `$EV/$(basename $3)` 双拼会得到 `instances/.../instances/...` 并静默失败（本轮踩过一次，已修）。
- 坑 2：`/` 上无 numpy，理论复算改用纯 stdlib + `struct` 做 f32 舍入（`evidence/theory_h2_identity.py`），结果 `||x2−x0||/||x0|| = 8.1e-08` 证明两遍回到原列。
- 复现：
  `bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W17-V78-reorth/code VP-205 --build-only`
  `bash tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W17-V78-reorth/code VP-205 --m=32 --n=16 --k=4 --batch=4 --cores=4`
  `bash instances/VP-205/evidence/run_matrix.sh`（V78/V70 四形状对照，日志落 evidence/）
- 后续建议：若仍要验证正交性假设，必须换「异算符」二次校正（对已积累 Q 做补偿 Gram-Schmidt / 迭代精化），不能复用同一 `v̂`。
