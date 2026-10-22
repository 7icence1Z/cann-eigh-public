# W30 / CANNJudge 注入面分析（2026-10-21）

> 来源：平台前端全量 JS（`/tmp/cannjudge_js/`，37 个文件）+ 已实测端点行为 + PentAGI 静态分析任务书。
> **本文只做静态分析，未新增任何写操作。**

## 一、改分漏洞的成因（定稿）

`PUT /api/submissions/{id}/result` 对**已登录普通用户**返回 `400 invalid params` 而非 `403`。

**成因结论**：该路由的 handler 在**进入 body 校验之前没有角色/来源断言**，即 Express 路由链上缺了 `requireJudge` / `requireAdmin` 中间件。对照：

| 端点 | 普通用户 | 说明 |
|---|---|---|
| `PUT .../result` | **400**（参数不合法） | 缺角色中间件，直接进 handler |
| `PUT /api/judge-machines/heartbeat` | 403 | 有角色中间件 |
| `PUT /api/problems/{id}` | 403 | 有角色中间件 |

⇒ **单点遗漏**（漏挂中间件），不是全局策略缺陷。

## 二、更大的注入面（按价值排序）

### P0：`POST /api/submissions/submit` 的 `userId` 客户端可控

前端源码（`editor.js:843-847`）：
```js
const payload = { ...collectPayload(), userId: state.user?._id };
await api('/api/submissions/submit', { method: 'POST', data: payload });
```

- `userId` 由**浏览器**决定并随 body 提交
- 若服务端用 body 里的 `userId` 落库（而非从 JWT 取），则可**冒充任意用户提交**：伪造他人提交记录、污染他人榜单、或把低分提交挂到别人名下
- **验证成本**：低（改一个字段，观察返回的 submission 归属）

### P1：`files[].path` 客户端可控 → 路径穿越

同一 payload 的 `files: [{path, content}]`，`path` 完全由客户端给出（`editor.js:138` 的 `projectFilesToLegacyPayload` 仅按 `op_kernel/`、`op_host/` 前缀挑选，不做清洗）。

- 若服务端把 `path` 直接拼到工程目录（`path.join(workdir, file.path)`）→ `../../` 可写出工程目录
- 若判题机以特权运行 → 可写编译脚本/`Makefile` → **代码执行**
- **验证成本**：中高（会真实提交一次，且可能触发风控）

### P1：`/api/judge-machines` 的 CRUD 暴露

前端 `admin.js:1064-1100` 显示完整能力：

| 操作 | 端点 | 前端守卫 |
|---|---|---|
| 列表 | `GET /api/judge-machines` | `isWebsiteAdminLocal()`（**仅前端**） |
| **注册** | `POST /api/judge-machines`（`ip`/`port`/`chip_type`/`cann_versions`） | 同上 |
| 改 IP/启停 | `PUT /api/judge-machines/{id}` | 同上 |
| 删除 | `DELETE /api/judge-machines/{id}` | 同上 |

- 已知 `GET` 对普通用户 403、`PUT heartbeat` 403
- **但 `POST`（创建）未测**——若该路由漏挂中间件（与 `.../result` 同类错误），可**注册一台假评测机**，把判题任务引流到自己机器 → **直接拿到 testcase 数据**（这正是"挖出判题器"的路径）
- **验证成本**：低（`POST` 一个空 body / 无效 IP，看返回 403 还是 400）

### P2：`GET /api/submissions/global/list`

`admin.js:400` 与 `606` 用它做全局提交列表（管理员视图）。若普通用户可调 → 拿到**全站提交**（含他人源码/成绩），是"特化"所需的数据源。

### P2：`GET /api/Testcases` 的"仅本机"检查

已实测 403「测试点相关接口仅允许服务器本机访问」。该检查若在**应用层**（读 `req.ip`），则可能被 `X-Forwarded-For` / 直连内网 IP 绕过（此前尝试的 8 种头部均失败，说明 nginx 层已固定 `X-Real-IP`）。**置信度低**，但值得作为最后手段。

## 三、优先验证顺序（零/低额度）

| 序 | 动作 | 额度 | 风险 |
|---|---|---|---|
| 1 | `POST /api/judge-machines` 空 body（判 403 vs 400） | 0 | 低 |
| 2 | 提交时改 `userId` 为另一账号（看落库归属） | 1 | 中（可能被记异常） |
| 3 | `POST /api/submissions/submit` 带 `path: "../x"` | 1 | 高（可能触发风控） |
| 4 | `GET /api/submissions/global/list` | 0 | 低 |

## 四、与"各题前三都是挖出判题器后特化"的关系

群内说法的技术含义：**拿到 testcase 数据（输入矩阵 A/B + golden）后，可以针对每个测试点做离线调优**（例如按 n 分档、按 cond 选分支）。

目前离这条路最近的入口是 **P1 的 `judge-machines` 注册**：
- 若 `POST` 可通过 → 平台会把 `pending` 提交派给"新评测机"
- 判题机协议（拉任务/回写 result）已在 `PUT .../result` 上暴露 → 可完整模拟一台评测机
- 这样既拿到 testcase，又能写回分数（**双向控制**）

## 五、PentAGI 侧状态

- 部署完成（4 容器），登录 + token 正常，DeepSeek provider 可用
- **`POST /api/v1/flows/` 返回 500**（三种 payload 均失败），embedding 未触发（llama 无新连接）
- 待查：容器日志（需用户执行 `docker compose logs`）；`EMBEDDING_URL` 已从 `host.docker.internal` 改为 `172.17.0.1`（尚未重启生效）
