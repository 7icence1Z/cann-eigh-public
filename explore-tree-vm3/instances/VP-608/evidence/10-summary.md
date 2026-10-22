# VP-608 · W33 B3 · 列均衡 ubS 双字 + invS 位掩码守卫

- 基线：`cannjudge/lstsq/work/W32-V712-nonzero-clear/code`；变体：`cannjudge/lstsq/work/W33-VP608-colff2word-invguard/code`（sha256 `012a4fdb…454dc5`）。
- 假设：invS 的舍入/非有限是 nk-1 毒源的直接候选（只作用在 i=n-1 行）。
- 结论：**判据 1/2/3 全满足 ⇒ PASS**（本地两 shape PASS；invS 双字 + 位掩码守卫；diff 仅两段）。
  - 判据1：tikicpulib 变体 `--m=64 --n=16 --k=1` PASS（sol_worst_rel 3.143e-06，bad_sol/bad_res=0）、`--m=64 --n=64 --k=8` PASS（6.451e-05，bad_sol/bad_res=0）。
  - 判据2：`tinv2` 双字倒数（host 单测 worst relErr 3.497e-15 vs f32 `1/s` 4.470e-08 = 1.28e7x）；`f32_nonfinite` 用 `(cv.u & 0x7F800000U) == 0x7F800000U`，段1b+段4 两处调用，非有限 ⇒ `inv=1.0f`（全 0 列仍 1e30f）；kernel 注入 `s0=NaN` 后两段 inv 均打印 1.0（有限）且整例仍 PASS。
  - 判据3：`05-diff-scope.py` 结论 PASS —— 全树只 1 个文件不同，6 个 hunk 全部落在 helper 区 / tS 双字分配 / 段0 / 段1b / 段4；段1、段2、段3(QR)、段5(residuals) 零改动。
- 解端收益（附带观察）：64x64x8 `sol_worst_rel` 1.212e-04 → 6.451e-05（1.88x），`margin` 0.042→0.085；64x16x1 逐位不变（s 为 2 的幂，双字无差别）。单次 f32 缩放的消费者端只有 1/48 样本改善（f32 输出 ulp 限制，见 03-host 日志）——收益来自段1b 改变 QR 输入后的整链传播，不是单点舍入。
- 未做/禁区：真机未测（本实例禁止提交）；故「invS 非有限是 nk-1 毒源」这一**平台侧**因果仍未闭合，本地只能证明守卫在有限/非有限输入下行为正确。
- 合规门禁：`compliance_check.py` 规则1+2+3 全 0。
