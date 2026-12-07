# 05-真机与 W15（2026-10-19）

> 本目录是「真机（CANNLab 910B3）通道 + W15 上机工作流 + 平台五发结论」的归档入口。
> 上游：`../01-核心资产/lstsq工程/`、`../01-核心资产/eigh工程/`、`../00-规范与钩子/10agent-并行工作流-INDEX.md`

---

## 一、目录导航

```
05-真机与W15-20261019/
├── 真机环境/              # 浏览器修复 + 启停 API + CDP 脚本（可直接复用）
│   ├── CANNLab-无法使用排障-20261019.md   ★ 根因与修法
│   ├── CANNLab-browser-launcher.ps1      ★ 启动器（CDN 固定 IP + CDP 9222）
│   ├── 打开CANNLab无代理浏览器.bat        双击入口
│   ├── CANNLab工作台交接-20261016.md     实例/规格/额度
│   ├── CANNLab-接入操作手册-20261016.md   从零接入 7 步
│   └── cdp-scripts/                      全部 CDP 脚本（13 个）
├── 真机验证工作流/         # 两组并行 + 接替 + 上机作业单
│   ├── W15-真机验证问题清单.md            ★ 16 条待验证问题（A–E 五类）
│   ├── W15-两组并行与接替方案.md          ★ L1 本地组 / R1 上机组 + 接替协议 + 演练记录
│   ├── W15-上机实况与交接.md              ★ 实机做到哪一步、卡在哪、怎么续
│   ├── W14-P0A.md                          事实基准矩阵
│   ├── goal-card.md                        目标卡（T1=12/12）
│   ├── pipeline/                           pack/collect/judge 三段流水线
│   └── pipeline-runs/                      sim-r1 / sim-r2 演练产物
├── 平台结果/
│   ├── W15-RESULTS.md                     ★ 五发二分（V42/V44/V45/V47/V48）
│   ├── W14-RESULTS.md                     三发（H4/V41/H5）+ 坏点=4
│   ├── W13-RESULTS.md                     19 发
│   ├── W6/W7/W8-AUDIT-20261018.md          20 路审计
│   └── trial-ledger.jsonl                 80 行完整台账
├── 事故与稳定性/
│   ├── WSL崩溃事故报告-20261018.md        ★ 10GB 内存墙 / 应急预案
│   └── WSL崩溃通知.md
└── 交接与快照/            # 15 份桌面交接/快照（lstsq / verimode3 / eigh）
```

---

## 二、真机通道速查（2026-10-19 实测）

| 用途 | 手段 | 状态 |
|---|---|---|
| 启动/关机实例 | `POST https://web-api.gitcode.com/score-proxy/api/v1/shop/third-party/resources/{key}/start|stop?type=cann` | ✅（页面需点两次确认） |
| 打开 WebIDE | CANNLab 卡片「连接」→ 弹窗 `button.connection-method-modal__item` | ✅ 走 `dev.gitcode.com`（公网） |
| 读远端文件 | WebIDE 页面内 `fetch('https://127.0.0.1/oss-daf0db…/vscode-remote-resource?path=…')` | ✅ 稳定 |
| 发终端命令 | CDP `Runtime.evaluate` + `Input.insertText` + Enter | ⚠️ 时好时坏（头 3 次成功） |
| 新建终端 | `Ctrl+Shift+P` → `Terminal: Create New Terminal` | ✅ |
| 实例状态 | API `resources?type=cann` | ⚠️ 字段滞后，以页面 UI 为准 |

**已知不可用**：`10.205.x.x:9300` 直连（内网）；`gh` CLI（未安装）；DSH headless（缺 `DEEPSEEK_API_KEY`）。

---

## 三、W15 五发结论（一句话）

**b3 对 `solution[3nk]` 的写**是 4-batch 破坏源：
`写 1 个 float` 无害（V47）→ `写 4 KB` 全毁（V48）→ `写整块` 全毁（基线）；
同数据写到 workspace 无害（V44）；与 GlobalTensor 声明长度无关（V45）。
反例：c0（同 shape）基线 pr=1.0 ⇒ 破坏同时与 b3 的数据/时长相关。

**当前最好成绩**：lstsq 基线 `submit/code`（c0=1.0，1/12 Pass）；eigh `versions/20261016-m2-dwfix-largen`（6/12 Pass）。
