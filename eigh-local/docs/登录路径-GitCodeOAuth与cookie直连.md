# CANNJudge 登录路径：GitCode OAuth 与 cookie 直连

> 2026-10-10 实测。**结论先行**：本站账号体系与 CLI 的密码登录不兼容，唯一出路是复用浏览器会话。

## 一、根因（已确证，非猜测）

用户**从未设过 cannjudge 原生密码** —— 当初是点 **GitCode 登录**进的平台。

**实证**：
1. **app.js 里 OAuth 回调路由**（前端源码实读）：
   ```javascript
   renderAuthGitCodeCallback,
   { pattern: '/auth/gitcode/callback', render: renderAuthGitCodeCallback },
   renderHuaweiCallback,
   { pattern: '/auth/huawei/callback',  render: renderHuaweiCallback },
   ```
   前端路由全集：`/auth/login` `/auth/register` `/auth/register-email` `/auth/register-phone`
   `/auth/forget-password` `/auth/gitcode/callback` `/auth/huawei/callback`

2. **注册/重置只认 email**（假数据实测，未触碰真实凭据）：
   | 请求 | 响应 |
   |---|---|
   | `POST /api/users/register` `{"phone":...}` | `email, code and password required` ← **phone 被忽略** |
   | `POST /api/users/register` `{"email":...}` | `verification code expired` ← 只有 email 走得通 |
   | `POST /api/users/password/reset` | `email, code and newPassword required` |
   | `POST /api/users/login` `{account:手机号, loginType:'email'}` | `invalid email`(400) ← loginType 不匹配 |
   | `POST /api/users/login` `{account:手机号, loginType:'phone'}` | `账号或密码错误`(401) ← 格式过了，凭据不存在 |

   → **不存在"手机号账号"**；OAuth 用户没有原生密码 ⇒ CLI 密码登录**结构性走不通**。

3. 未登录时服务器**不下发 cookie**（`/api/users/captcha` 200 无 `Set-Cookie`）。

## 二、已确认存在的端点（GET 实测）

| 端点 | 状态 | 说明 |
|---|---|---|
| `GET /api/problems/{id}/ranking?page&size` | **200** | 公开排行榜（无需登录） |
| `GET /api/problems/{id}` | **200** | 题目详情 |
| `GET /api/users/captcha` | **200** | 图形验证码（SVG） |
| `GET /api/{problems,contests,submissions}/list` | 400 | **不是 list 端点** —— `list` 被当成 `{id}`，路由是 `/api/{资源}/{id}` |
| `POST /api/submissions/{list,global/list,mine,user}` | **404** | 不存在 |
| `GET /api/users/me` `/profile` `/info` `/user` `/self` `/current` | **404** | **全部不存在** |
| `GET /api/teams/mine` | **404** | 不存在 |
| `GET /api/users/{id}` | **404** | 不存在 |

**教训**：本平台路由是 `/api/{资源}/{verb-or-id}`，**不能靠猜**。`submissions/global/list` 虽是 app.js 里的字面量，直接 POST 仍 404（有前缀或方法不符）。

## 三、解法：cookie 直连（脚本已就绪）

`tools/cj.sh` 新增 `usecookie` 分支（含 `cookie_hdr.txt` 自动生成，`submit`/`result` 自动优先使用）：

```bash
# ① 取 cookie（二选一）
#    A. 浏览器 F12 → Application → Cookies → https://cannjudge.cn → 抄下来
#    B. Console 跑 tools/extract-cookie.js（会同时打印 cookie 名、页面里的 24 位 hex、端点探测结果）
echo 'name=value; name2=value2' > .cannjudge/cookie.txt   # 压成一行
chmod 600 .cannjudge/cookie.txt
bash tools/cj.sh usecookie        # 验证会话
```

**技术要点**：`curl -b <file>` 要求 Netscape 格式，而浏览器复制的是 `name=value` 串
→ 脚本统一压成一行后用 `-H "Cookie: ..."` 传，两种来源都能用。

**userId**：提交 payload 需要它；`/api/users/me` 类端点全不存在，
必须从浏览器（F12 Network 面板的任一已登录请求 / extract-cookie.js 输出的页面 hex）取。

## 四、待办

1. **用户在浏览器跑 `tools/extract-cookie.js`**，把输出贴回 → 定真实端点 + userId
2. 确定提交端点（`cannjudge_cli.py` 的 `submit` 用的是哪条路径）
3. 打通后：`usecookie` → `submit` → `result`

## 五、纪律

- **不注册新号**（比赛要求"用报名时的 AtomGit 账号"，新号可能致成绩无效）
- **不做绑定/解绑操作**
- 曾因短时高频探测登录接口疑似触发风控（401→400）→ **已停止对 `/api/users/login` 的探测**
