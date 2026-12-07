# CANNJudge 参赛项目（U-Illll 的队伍）

> 昇腾AI行业创新大赛——2026电力行业算子专场 · 预赛截止 **2026-11-06 12:00** · 决赛 11-15 广州
> 队伍：**U-Illll 的队伍**（ID 2108139935037054977，GitCode 用户名 U-Illll）

## 当前状态（2026-10-08 深夜）

| 项 | 状态 |
|---|---|
| 报名（GitCode 建队 + cannjudge 确认） | ✅ 完成（比赛页已显示"已完成报名"） |
| 算力邮件 | ✅ 已发送（本地 SMTP 直发 + 自测闭环；待主办方回复，继续盯） |
| P0a 调研 | ✅ 完成（P0a-调研/ 两份简报） |
| **P0b 四路调研** | ✅ R1（生态）· R2（eigh 算法）· R3（数学五连，codex）· R4（中文社区，DSH 68KB）· R5（其余题，Claude 组重试中） |
| **P0b 目标卡 v1 草案** | ✅ 已落盘 `P0b-目标卡/目标卡-v1-草案.md` → **待你拍板** |
| **CANN 9.0.0 开发环境** | ✅ **已装** `/home/wzh/go/ascend`（全组件+simulator+CPU 调试库；Ubuntu 26.04 原生装成功） |
| CPU 域 hello 算子验证 | ⏭️ D1 动作 |
| 云算力 | 赛事邮件申请中；备选 hidevlab（100h 免费）/CANNLab/启智 |

## 🚨 重磅情报（R4 发现）

**官方 `aclsolverCheevj` 任务书 + 完整设计文档**——与 eigh 几乎同一道题（Hermitian 版，实对称为其特例）：
- 官方算法 = **Jacobi**（与我们选型一致）
- 官方分工 = **VEC 做旋转+Q 累积 / CUBE 做 V·Q GEMM**（MIX AIC 1:2）
- 官方 Tiling：strideN=ceil(n,128)、aN=ceil(n,8)、UB 参数（⚠️ 192KB vs 256KB 待实测）
- 性能目标 0.8×A100；精度 golden = scipy.linalg.eigh
- **合规边界**：参考设计思路合规（知识），照抄代码/调官方 solver 接口违规

→ eigh 路线从"自研推断"升级为"**对齐官方设计后自研实现**"。

## 战略（已拍板）

- **主攻 eigh** + 全部 9 题尽力合格（教材全覆盖）
- 裁决 = zen `gpt-6.1-sol`；批评者池 = 网页DS + go×2 + zen×2 + CC/haiku（全通）
- 判分战术：全用例通过才计分（0/1 门禁）· **同分按提交时间**（早提交有价值）

## 目录结构

```
cannjudge-项目/
├── README.md                     ← 本文件
├── P0a-调研/                      （环境/官方资源 + eigh 技术路线）
├── P0b-调研/                      （R1-R4 报告 + R5 待产；_taskbooks/ 任务书）
├── P0b-目标卡/                    （目标卡-v1-草案.md ← 待拍板）
└── （后续：教材/、eigh/ 工程、code/）
```

## 关键链接

- 比赛页：https://cannjudge.cn/public/2026_electronic
- 提交主仓：https://gitcode.com/cann/cann-ops-competitions（**回追 Cheevj 原文处**）
- 学习中心：https://gitcode.com/cann/cann-learning-hub
- CANNLab 云：https://gitcode.com/org/cann/cannlab ｜ hidevlab：https://hidevlab.huawei.com/

## 基础设施备忘（本机）

- CANN 激活：`source /home/wzh/go/ascend/cann/set_env.sh`
- python 3.13.16 备用：`/home/wzh/go/python313/bin/python3.13`
- zen 桥（已修，走 7890 代理）：`ensure-zen-bridge.sh`；codex/claude 入口已注入 NO_PROXY 豁免
- 工作区约束：工具链在 `~/go`（ext4 可写）；宿主写通道 `wsl.exe -u wzh/-u root`
