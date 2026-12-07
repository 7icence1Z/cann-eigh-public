# CANN 算子竞赛 · 联系话术与资料包

> 用途：邀请/请教候选队友。**群发版不宣扬队伍、参赛一笔带过。**
> 主办：华为 CANN / 昇腾（题：eigh 等线性代数算子，AscendC 开发）

---

## 一、话术 A —— 给【肖本翔】（超算队学长，最对口）

**渠道**：邮件 `12312422@mail.sustech.edu.cn`（或 QQ 马二大家庭/好友）

> 肖学长好！
> 我是 26 级树仁书院的汪子恒（马二大家庭群里，和肖本翔学长同群）。冒昧打扰 —— 我最近在打**华为 CANN 昇腾算子竞赛**，赛题是昇腾上的**线性代数算子**（特征值 `eigh` 一类），需要做 AscendC kernel 的性能优化。
> 看到学长在**超算队**做**算子优化、大模型推理优化**（还优化过 DeepSeek-R1 全参），方向和这个几乎完全重合。想请教几个算子性能优化的问题，如果学长有兴趣，也希望能一起交流/组队备赛 —— 我这边可以做 host 侧和数值算法部分，也能跑实验打杂。
> 方便的话能给几分钟吗？谢谢学长！

---

## 二、话术 B —— 给【邱亮玮】（计算机系大四）

**渠道**：微信/QQ/GitHub 私信（或经其 CS304 队友转达）

> 邱学长好！
> 我是 26 级的汪子恒。在准备**华为 CANN 昇腾算子竞赛**（昇腾 AscendC 算子开发，赛题偏线性代数）。看到你们做过 OpenCrab 这种 AI Agent 全栈项目（Python + Rust/Tauri），工程能力很强。
> 想请教下昇腾/底层性能方面的经验，如果学长有兴趣也可以一起交流备赛 —— 我做数值算法 + host，工程/系统侧可以靠你。方便的话想加个联系方式细聊，谢谢！

---

## 三、话术 C —— 微电子群发版（低调，不宣扬队伍）

**渠道**：微信群「南科新生微电子交流」等

> 各位学长学姐好！
> 我是 26 级的汪子恒，最近在准备一个**算子开发相关的比赛**（昇腾 AI 处理器上的底层算子性能优化）。因为是偏硬件/底层的方向，想请教一下做微电子/芯片方向的学长学姐：
> 有没有对**算子优化、体系结构、或者 AI 芯片**感兴趣的同学，愿意一起交流探讨？我对 verilog / 芯片设计这块还在入门，很想跟大家一起学、一起做点东西。方便的话可以私戳我~

> ⚠️ 注意：此版**不提"组队/队伍/名次"**，只作"交流+感兴趣同好"，避免宣扬参赛队伍。

---

## 四、资料附录 · 竞赛官方链接

| 用途 | 链接 |
|---|---|
| **官网/登录入口** | https://cannjudge.cn  （`POST /api/users/login`，用报名时的 **AtomGit/GitCode 账号**登录） |
| **报名入口** | https://competition.gitcode.com/competition/2097551679805423618 |
| **题目页（eigh）** | https://cannjudge.cn/public/2026_electronic/eigh |
| **上传/提交页** | https://cannjudge.cn/public/2026_electronic/eigh/submit |
| **下载官方骨架/题目包** | https://cannjudge.cn/api/problems/6ab0ff0ab0477ec41e34ea53/package （`GET`，**无需登录**，返回 ZIP；模板另见 `/api/problems/{id}/template`） |
| 提交 CLI（官方 skill） | `tools/cannjudge-submit/cannjudge_cli.py`（登录 `login.sh --account <邮箱/手机>`） |
| GitCode 登录说明 | `docs/登录路径-GitCodeOAuth与cookie直连.md` |

**提交报文**：4 份源码文本 = `op_kernel/linalg_eigh_tiling.h` + `op_kernel/tiling_key_linalg_eigh.h` + `op_host/linalg_eigh.cpp` + `op_kernel/linalg_eigh.cpp`

---

## 五、资料附录 · 竞赛平台端点（2026-10-10 实测，无无需登录/需登录标注）

**判据法：403=存在但权限不足；404=不存在**

**公开（无需登录）**
- `GET /api/problems/{id}` — 题面
- `GET /api/problems/name/{name}?contestId={cid}` — 按名取题
- `GET /api/problems/{id}/template` — 模板
- `GET /api/problems/{id}/package` — 题目包 ZIP
- `GET /api/problems/{id}/ranking?page=&size=` — 排行榜（含逐 case time/precision_ratio/status）
- `GET /api/groups/public` · `GET /api/groups/name/{name}`
- `GET /api/contests/group/{groupId}`
- `GET /api/users/captcha` — 登录验证码

**需登录 🔑**
- `POST /api/users/login`
- `POST /api/submissions/submit` — **提交**
- `GET /api/submissions/{sid}` — 单提交详情（看他人→403）
- `POST /api/submissions/global/list` — 全局列表（401）
- `GET /api/submissions/user/<userId>?withCount=1&skip=0&limit=20&order=desc&strict=1` — 我的提交

**前端路由**
`/public/:contest/:problem` · `.../ranking` · `.../submit` · `.../submission/:sid` · `/me/submissions` · `/admin/judge` · `/admin/submissions`

---

*生成：2026-10-10 · 资料源 `cannjudge/eigh/docs/`*
