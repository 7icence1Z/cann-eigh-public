# 任务：Claude 网页版（claude.ai）通道——阶段 1：可达性验证 + 伪装配置 + 登录态盘点

你是执行体（pi）。本机 WSL2 + Windows 侧浏览器。

## 硬约束（纪律，不可违反）
- 必须经 ISP 住宅代理访问 claude.ai：`socks5://127.0.0.1:7893`（us1）/ `7894`（us2）/ `7895`（jp1）。
- **每 5 小时、每个 ISP 通道对 claude.ai 的询问 ≤10 次**。本次任务总预算 **≤5 次请求**（一次页面加载=1 次）。省着用，绝不刷新硬试！
- 全链路伪装：浏览器语言 en-US、时区与 US 出口一致、禁 WebRTC 泄露、DNS 走代理远端解析。

## 完成标准
1. `/mnt/c/Users/汪子恒/win-claude-web/REPORT.md`：可达性结论（claude.ai 在 ISP 代理下是否打开/是否被 CF 拦）+ 伪装实际读数。
2. 伪装读数：navigator.language、navigator.languages、Intl.DateTimeFormat().resolvedOptions().timeZone、navigator.webdriver、WebRTC 候选 IP 是否泄露——全部写进 REPORT.md。
3. 登录态盘点：profile 全新则无登录态；列出页面提供的登录方式；若需要凭据/账号而本机没有，明确报告"需要 X"（**不擅自注册**）。
4. `/mnt/c/Users/汪子恒/win-claude-web/send.mjs`（骨架，含计数注释）+ `/mnt/c/Users/汪子恒/win-claude-web/COUNT.md`（台账，记本次所有 claude.ai 请求）。

## 坐标
- `/home/wzh/go/regfarm/restart-reg-edge.sh <port> <profile> <proxy> <url>` — 启动 Windows Edge+CDP。
- `/home/wzh/go/regfarm/cdp.mjs` — CDP 原语（node v22，内置 WebSocket）。
- `/mnt/c/Users/汪子恒/reasonix-scripts/fix-prefs-us1.ps1` — 语言/时区/WebRTC 的浏览器偏好先例，先读它。
- `/home/wzh/go/regfarm/start-reg-edge.ps1` — 启动参数（看它是否支持传语言/时区；不支持可先备份 .bak 再小幅修改，或改用 CDP Emulation 域）。

## 步骤
1. 读 fix-prefs-us1.ps1、start-reg-edge.ps1，确定伪装手段（首选启动参数；次选 CDP `Emulation.setLocaleOverride` + `Emulation.setTimezoneOverride`）。
2. 启动：`bash /home/wzh/go/regfarm/restart-reg-edge.sh 9226 claude-web socks5://127.0.0.1:7893 https://claude.ai/`  ← **计数 1**
3. sleep 10；curl CDP 确认活；读页面状态 + 伪装读数（见完成标准 2）。
4. 判读：到达 Claude 界面/登录页 = 可达 ✅；CF block / captcha / 403 = 记录并停下（不刷新硬试）。
5. 登录盘点：eval 读页面按钮/提示，列登录方式。搜索本机只读是否存在现成 claude.ai 凭据（`grep -ril "claude.ai" /home/wzh/go --include="*.env" --include="*.json" -m1 | head`、/mnt/c/Users/汪子恒/reasonix-scripts 同查）——没有就报"需要账号"。
6. 落盘 REPORT.md / send.mjs / COUNT.md。

## 纪律
- 不刷页面；完全按预算来。遇 captcha：停，记录，结束。
- 不要动 /mnt/c/Users/汪子恒/cannjudge-bot、Desktop、/home/wzh/go/cannjudge。

## 交卷
最终消息：可达性结论 + 伪装摘要 + 账号状态/卡点 + 报告路径（≤300 字）。
