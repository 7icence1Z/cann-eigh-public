# W1 波次报告 · 并发与容量（2026-10-17 17:22–18:00）

## 一、结论

**框架跑通，6/6 实例产出机器可判结论；其中 1 个确定 FAIL、5 个 INCONCLUSIVE。**
INCONCLUSIVE 不是"跑挂了"，而是**任务书缺可执行入口/前置条件** —— 这是本波最值钱的产出。

| VP | 判决 | 关键数据 | 阻塞点 |
|---|---|---|---|
| VP-01 单通道并发上限 | **FAIL** | gemini：2 并发 13/20=65%（p95 67.1s）、4 并发 13/20=65%（p95 35.1s）、**429=0** | 空正文（200 + content 空）+ 长尾；判据要求成功率≥95%、p95<30s |
| VP-02 模型数≠容量 | INCONCLUSIVE | 7789=37 个模型、8080=13 个；配置 4 组，cap 均 1 | 账号归属无法 API 审计；未做"临时提 cap→2 并发"受控实验 |
| VP-03 中央租约（60 逻辑 agent） | INCONCLUSIVE | 中间态 result（"测试进行中"），进程仍在跑 | 中途写 result.json 被旧逻辑当最终态（已修：30s 静置 + `final` 字段） |
| VP-04 6 进程内存安全 | INCONCLUSIVE | 采样了 resource-monitor，但当时仅 4~5 个 reasonix 且 critic_pool 未接租约 | 目标场景（6×6）不存在，无法判峰值 |
| VP-05 文件系统并发 | INCONCLUSIVE（ext4 侧 PASS） | ext4：6 进程 × 900 SQLite 写，lock=0，1MB 写 p95=**5.1ms** | `/mnt/c` 根是 `ro`；只有 `/mnt/c/Users/汪子恒` 是 `rw`（已补 how） |
| VP-06 出口并发风控 | INCONCLUSIVE | 未发外部请求（拒绝无授权端点） | 任务书未给端点（已补 how：只用本机回环 `lease.py loadtest`） |

## 二、串行提交验证（成功）

- 6 个结果依次 enqueue → 单 worker FIFO → 70s 闸门 → `reports/submissions.jsonl`
- `quota 4/50`，`JUDGING=4`、0 重复 sid、0 双发
- 幂等实测：同 payload 二次 enqueue 返回同一 id

## 三、本波暴露并已修的 6 个缺陷

1. 弱模型漂移（`<｜｜DSML｜｜>` 伪工具调用）→ 强制 `--model gpt-6-luna`
2. `.exit` 存在即当结论 → 三返回值 + 无 result 重试 2 次
3. `dispatch_m3.sh` 相对路径 → 入口转绝对路径
4. 有 4 个 `NO_RESULT` 被误入队 → 改为重试，不 enqueue
5. 判据缺 `how` → registry 加字段并在 brief 渲染（W1 六点已补全）
6. 中间态 `result.json` 被当最终态 → 30s 静置 + `final:false` 拦截

## 四、待修（阻塞 W1' 重跑）

| 项 | 影响 VP | 修法 | 工作量 |
|---|---|---|---|
| `critic_pool.py` 未接 `gate/lease.py` | VP-04（以及所有需要 6 并发的点） | 加 `--via-lease` 开关，内部改调 lease.chat | 1~2h |
| 提 cap 的受控实验无授权流程 | VP-01/02 | 备份 yaml → 改 cap → 测 → 立即回滚；写进 how（已写） | 已写，需执行 |
| 60 并发的排队时长未标定 | VP-03 | 先跑 `--total 12` 标定单请求 p95，再外推 60 | 30min |

## 五、W1' 重跑清单（预计 40~60 分钟）

1. 修 critic_pool 接 lease（前置）
2. 重跑 VP-02（受控提 cap 到 2）、VP-03（60 并发，`loadtest`）、VP-04（6×6 真场景）、VP-05（9p 用 rw 路径）、VP-06（回环 40 并发）
3. VP-01 保留 FAIL 结论（gemini 空正文率 35% 是真问题，需换通道或加 retry）

预期：W1 至少 3 个点可拿到 PASS/FAIL 的确定结论，其余风险项明确降级。
