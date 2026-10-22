# 任务：搭建 ChatGPT 网页版自动问答通道（端到端验证）

你是执行体（pi）。本机 WSL2 + Windows 侧浏览器。目标：让 ChatGPT 网页版（chatgpt.com）能通过脚本发送消息并读回回复。

## 完成标准（必须全部达成）
1. 可复用脚本 `/mnt/c/Users/汪子恒/win-webchat/send.mjs` 存在：接受消息文本（参数或 --file path）→ 发送到 ChatGPT 网页版 → 轮询读取完整回复 → 打印到 stdout。
2. 端到端证明：发送 `Reply exactly: PONG-GPT-WEB`，脚本读回该回复（真实命令与输出写入 VERIFY.md）。
3. `/mnt/c/Users/汪子恒/win-webchat/VERIFY.md` 落盘：启动命令、发送命令、回复原文、时间戳。

## 关键坐标（先读这些）
- `/home/wzh/go/regfarm/restart-reg-edge.sh` — 用法 `bash restart-reg-edge.sh <port> <profile-name> <proxy> <url>`；启动 Windows Edge+CDP；profile 在 Windows `%USERPROFILE%\AppData\Local\Temp\<name>`；脚本自带"关闭旧实例"逻辑。
- `/home/wzh/go/regfarm/cdp.mjs`、`blind_type.mjs`、`click_at.mjs` — CDP 原语（node 脚本，连 `http://127.0.0.1:<port>`）。先读它们的使用方法；node 是 v22（内置 WebSocket，无需 npm 包也能连 CDP）。
- `/home/wzh/go/regfarm/qqmail.py` — 邮箱 OTP 读取（`cg-001@koimail.dpdns.org` 的信箱）。先看脚本头部注释了解用法；输出目录用 /tmp。

## 步骤
1. 启动：`bash /home/wzh/go/regfarm/restart-reg-edge.sh 9225 cg-web socks5://127.0.0.1:7893 https://chatgpt.com/`
   （7893=ISP us1；如启动脚本报代理错，试 socks5://127.0.0.1:7890）
2. sleep 8；`curl -s http://127.0.0.1:9225/json/version` 确认 CDP 活；`curl -s http://127.0.0.1:9225/json` 拿到 page 的 webSocketDebuggerUrl。
3. 用 CDP `Runtime.evaluate` 读页面状态：是登录页还是聊天页。（写一个你自己的最小 node 脚本或复用 cdp.mjs。）
4. 若未登录 → 登录流程：优先"邮箱 + OTP"。cg-001 的历史登录方式是邮箱验证码（OTP）。用 qqmail.py 收码（耐心轮询等待邮件）。页面上按提示操作（真实输入：先 click 输入框再输入；OTA 验证用 CDP Input.insertText 或逐字键入）。
5. 登录后：
   a. 在真实 DOM 中定位输入框与发送按钮的选择器（不要猜；用 evaluate 查 `document.querySelectorAll('textarea, [contenteditable="true"]')` 之类，实测找到正确元素）。
   b. 写 send.mjs：读消息 → 定位输入框 → 真实输入 → 发送（Enter 或按钮）→ 轮询（每 1-2 秒）读最后一条 assistant 消息，文本连续 N 次不变且停止生成（发送按钮态/停止按钮消失）→ 输出回复 → 退出码 0。
6. 验证：`node /mnt/c/Users/汪子恒/win-webchat/send.mjs "Reply exactly: PONG-GPT-WEB"` → 应读回 `PONG-GPT-WEB`。
7. 写 VERIFY.md（真实证据）。

## 纪律
- 账号正常使用；只发这一条验证消息，不要多发。
- 不要动 `/mnt/c/Users/汪子恒/cannjudge-bot`、`/mnt/c/Users/汪子恒/Desktop` 下任何东西，也不要动 `/home/wzh/go/cannjudge`。
- 遇短信验证/硬风控：停下，把状态写进 VERIFY.md，如实结束（不硬闯）。

## 交卷
最终消息：done/blocked + 脚本路径 + 一条关键证据命令及输出摘要（≤300 字）。
