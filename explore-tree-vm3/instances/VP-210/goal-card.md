# 目标卡 · VP-210

- 假设：W17 的 10 个候选里，至少 1 个会与历史基线指纹同源（零信息）；入队前用 result_fp 先验闸门 + EIG/成本排序可把 ≤10 发预算用在最高信息量实验上。
- 判据：

```
J1 指纹审计：用 tools/result_fp.py 与 trial-ledger.jsonl，输出 W17 各变体的「先验指纹风险」（是否可能与 34 个基线指纹同源），
   并对 enqueue.py 的 --predicted-pr / --mechanism-family 做一次 dry-run 拒绝测试（不得真入队 platform）。
J2 排序表：按 EIG/成本 输出提交顺序（含依赖：VP-206→VP-209、VP-207→VP-208），写 reports/W17-submit-order.md。
J3 预算：总发数 <= 10，并给出「每发失败后的下一步」决策树。
J4 回滚点：记录 submit/code 关键文件 md5（op_kernel/linalg_lstsq.cpp 应为 ef23678c78bb0d7e0d8643c78b452812）与 W17 变体目录清单。
J5 合规：确认所有 W17 变体均为 f32、无 double、未改 solution 写回路径（grep 证据）。
J1-J5 全满足 → PASS。零真机额度。

```
- 范围边界：仅本验证点；不改其它实例；不提交平台
- 预算：15 分钟
