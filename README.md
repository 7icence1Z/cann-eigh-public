# CANNJudge · eigh / lstsq 最好版本与真机结论

> 归档日期：2026-10-19 · 来源：本地 `CANNJudge-总库`（68 MB / 2546 文件）
> 本仓库只放**可复现的最小资产**（源码 + 结论），完整归档在本地总库。

---

## 1. eigh（`linalg_eigh`）

| 项 | 值 |
|---|---|
| 平台最好成绩 | **6 / 12 Pass** |
| 对应提交 | `6ad30b9a193e507d8e5097ed`（2026-10-17 13:46 回滚恢复 6/12，整批 181 s） |
| 同分提交 | `6ad30845193e507d8e4b9d80`、`6ad30c65193e507d8e51c736`、`6ad30da9193e507d8e53971a`（均 6/12） |
| 源码位置 | `eigh/best-submit-6of12/`（当前 `submit/code`）、`eigh/versions/20261016-m2-dwfix-largen/`（2 文件快照 + host/tiling） |
| 关键结论 | n>128 真跑会导致整批 12 case 全部 `FileNotFoundError`；n=200 两个 case 合计 +150 s（各 ~75 s），必须压进墙内；n=256（tc2/tc8）短期无望 |
| 已排除的优化 | `gm-ub-cache`（+20%）、`vbrow`（+23%）、`colcache`（+20%）在 n≤128 全部负收益 |


### 1.1 附：均分最高的 A2 计榜版（2026-10-14）

| 项 | 值 |
|---|---|
| 均分 | **73.32%**（58.47% → 73.32%） |
| pr 逐位 | `[1.0, 0.9336, 0, 1.0, 0.9801, 0, 1.0, 0.9453, 0, 1.0, 0.9804, 0]`（tc0/3/6/9 = Pass） |
| 源码 | `eigh/versions/vA2-submitted-20261014/` |

> 口径说明：**最高均分 = 73.32%（A2，10-14）**；**最高 Pass 数 = 6/12（10-17 系列）**。两者是不同版本，按需取用。

## 2. lstsq（`linalg_lstsq`，driver=`gels`）

| 项 | 值 |
|---|---|
| 平台最好成绩 | **1 / 12 Pass**（c0 全对，pr=1.0） |
| 源码位置 | `lstsq/best-submit-1of12/`（= 平台验证不 RE 的干净基线 `v13-mixguard`） |
| 12 case pr | `1.0, 0, 0.751628, 0,0,0, 0,0,0, 0,0, 0.99875` |
| 已钉死的根因（W14） | **坏点 = 4 个 batch**：1/2/3 个 batch 全对（V41 pr=0.75），跑满 4 个全错（连 b0–b2 一起毁） |
| 已钉死的根因（W15） | **b3 对 `solution[3nk]` 的写**是破坏源：写 1 个 float 无害（V47）、写 4 KB 全毁（V48）、写整块全毁（基线）；同数据写到 workspace 无害（V44）；与 GlobalTensor 声明长度无关（V45） |
| 反常事实 | c0（与 c6 同 shape、time≈208 µs）基线 pr=1.0，c6=0 ⇒ 破坏与 b3 的数据/时长相关，不是纯容量问题 |
| 累计排除 | 35 类（读/写路径、对齐、并发、单核、UB 越界、MIX、编译器布局、常量折叠、volatile、句柄重建、PRINTF、tiling 读取、residuals 口径、touch 修复、写回旁路、buffer 长度、单次 DMA 上限） |

## 3. 真机（CANNLab 910B3）结论

- 平台本身没坏：CANNLab 前端「无法使用」= Chrome DNS 把 `cdn-static.gitcode.com` 解析到死节点（`58.205.193.77/78`），用 `--host-resolver-rules` 固定可达 IP 后恢复。
- 实例：`DevEnvC_Mkwfh`（a2 / 910B3 / CANN 9.0.0）/ `DevEnvC_cpu90`；额度 658/720 核时、100/100 卡时。
- 启停 API：`POST https://web-api.gitcode.com/score-proxy/api/v1/shop/third-party/resources/{instance_key}/start?type=cann`（页面需点两次确认）。
- WebIDE 走 `https://dev.gitcode.com/devdesktop/webide/instance/{id}`（**公网可达**；内网 `10.205.x.x:9300` 不可达）。
- 远端文件读回：WebIDE 页面内 `fetch('https://127.0.0.1/oss-daf0db…/vscode-remote-resource?path=…')`，**稳定**。
- 远端命令执行：CDP 驱动 xterm **时好时坏**（字符进 textarea 但 Enter 不提交）⇒ 建议「人工执行一条 + 自动读回」混合模式。
- `start_time` / `expire_time` / `used_duration` 是**占位值**（每次查询变成查询时刻），不能用于计时。
