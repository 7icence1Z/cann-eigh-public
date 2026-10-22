# VP-501 notes · g01-golden-family

- **怎么测**：`instances/VP-501/work/` 下用 numpy/scipy 造 6 组 shape（由 total=n*k*batch 反推）× 3 seed 的 cond<=1e3 数据（`matrices.py`）；算 7 个候选 golden（`lstsq_impl.py`：G1=gelss/G2=gelsy/G3=numpy f32 朴素 QR/G3L=LAPACK sgeqrf 顺序/G1f,G2f=f32 输入），把 kernel v13-mixguard 逐行复刻成 `ours_lstsq`（tsum_add 补偿 + 非单位化 Householder + 逐列右到左回代），按 `1e-4+1e-4|y|` 统计匹配（`match_table.py`），再跑 cond 扫描与 c2 列均衡签名尝试（`precision_experiment.py` / `c2_signature.py`）。
- **结论**：INCONCLUSIVE。J1-J3 完成；J4 签名复现三处失败（详见 `evidence/report.md` §4）：nk-1 在本地无特殊性、c2 的「列均衡 +736 元素」在 CPU f32 复刻上完全不出现、失配率只在额外放大假设下与平台对齐。倾向 H-B（低-中置信度），不作为结论。
- **关键坑 1**：系统 python 无 numpy，必须用 `/home/wzh/go/qwen-pool/venv/bin/python`（numpy 2.5.3 + scipy 1.18.1）。
- **关键坑 2**：G1/G1d/G2 在 f32 输出上**逐位相同**（f64 差 1.7e-16）——「SVD vs QR」在 f32+1e-4 框架下不可区分，原假设的二分实际是「f64 族 vs f32 无补偿族」。
- **关键坑 3**：TwoSum 的 `sum-(t-bb)` 一般**不为 0**（只有 |sum|>=|x| 时才精确），不能简化成 `comp+=x-bb`；用 `np.cumsum` 顺序化 + 完整 term 才与逐元素参考 200/200 逐位一致。
- **关键坑 4**：平台 `nk-1` 是门禁/末元素结构性问题（W20 §四），不是数值分歧；本地 25 组里 nk-1 失配占比与均匀期望一致——不要再从 golden 族角度解释 nk-1。
- **复现**：`cd instances/VP-501/work && P=/home/wzh/go/qwen-pool/venv/bin/python && $P matrices.py matrices.npz && $P selftest.py && $P match_table.py matrices.npz match_table.json --tag=main && $P analyze.py && $P precision_experiment.py && $P c2_signature.py`（总计约 3 分钟；`matrices.npz` 23MB 可随时重生成）。
- **下一步（零额度可做）**：拿到平台 c2/c8 的原始 A/B（或随机种子）后，直接 `match_table.py` 对每个候选算失配数即可定论；否则用真机 1 发做 report.md P1 实验（去掉 ours 点积补偿看 c2 失配数升降）。
