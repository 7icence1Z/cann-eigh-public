# VP-310 notes（n10-budget · 元任务，零额度）

1. **怎么测的**：只读三类源——`registry/verification-points.yaml` 的 W17/W18/W19 定义、`instances/VP-2xx|30x/result.json` 的实测结论、`canjudge/lstsq/trial-ledger.jsonl`（104 行）的 pr/quota 历史。三个脚本 `evidence/regen_*.py` 分别产出树快照、判读指纹、EIG 表。
2. **J1**：23 节点 → 存活 14 / 死路 3（V74、V77、V78）/ 未决 1（V73 本地无判别力）/ 已结算 5；W18 三节点未启动，W19 九节点运行中。
3. **J2**：3 发 = `n-c-zero-shot`(VP-211) → flat 则 `n-r-one-shot`(VP-212) → 仍 flat 则 `n-writeback-probe`(VP-213)；每发四分支（confirm/flat/partial/build-fail）写死。判读基准用 ledger 12 维 pr 指纹（V61 = `0.984375, 0.998047, 0.751302, 0.984375, 0.999674, 0.99875`）。
4. **J3**：EIG（6 假设、H(prior)=1.871 bit）：E1 1.188 > E2=E3 0.748 > E6 0.459 > E7 0.326 > E5 0.292 > E4 0.021。条件链 1.188+0.35×0.863+0.30×0.971=1.782 ≤ 1.871。
5. **坑 1**：W19 的 10 个节点里没有"干预式 K3 判决"——VP-301 只读 bits、不改数值，pr 必与 V70 逐位相同，EIG≈0.02（PRINTF 不可见时 0）；第一发必须用 W18 的 VP-211（VP-301 骨架 + 一行 `SetValue`）。
6. **坑 2**：VP-301 的 J5 判据"|C|∈[0.2,1.0] ⇒ K3 确认"不可判定——H2/H3/H4 下 C 同样正常；判据要改成"置 0 后的 12 维 pr 指纹"。
7. **坑 3**：V61（置 0）与 V62（置 1）pr 指纹完全相同 ⇒ 判据只对"是否消除大值污染"敏感，不能用来区分 0/1 的写回值。
8. **复现**：`python3 instances/VP-310/evidence/regen_snapshot.py`、`regen_fingerprints.py`、`regen_eig.py`；报告 `reports/W19-trial-budget.md`。
9. **合规**：零真机提交、未启动 worker、未改 `submit/code`；写入仅 `instances/VP-310/`、`reports/W19-trial-budget.md`、`canjudge/lstsq/explore/lstsq/n10-budget.md`。
