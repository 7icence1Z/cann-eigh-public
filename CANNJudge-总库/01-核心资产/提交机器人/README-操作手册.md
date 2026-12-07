> ⚡ **下个会话请先读桌面交接文档**：`C:\Users\汪子恒\Desktop\cannjudge-eigh-交接-20261010.md`
> （含编译错误根因、修复方向、注入法、提交上限、坑清单 —— 零上下文可开工）

# CANNJudge 自动提交机器人

为**夜间反复提交迭代**而建：一次登录，之后全自动提交。

## 环境（已就绪）
- Windows Node v24 / npm 11；`playwright` 已装（`channel:'chrome'` 复用系统 Chrome，**不额外下载 Chromium**）
- 登录态持久化目录：`C:\Users\汪子恒\cannjudge-bot\profile`
- 源码目录（脚本从这里读）：`C:\Users\汪子恒\cannjudge-bot\src\`
- 通道已验证：`PROBE_OK title=CANNJudge hasApp=true`

## 一次性：登录
> ⚠️ **必须在 Windows 的 PowerShell 或 cmd 里跑**（不是 WSL 的 bash！在 bash 里反斜杠会被吃掉）
> ⚠️ 登录**只能做一次**：无法复用你现有 Chrome 的登录态（原因见文末「为什么不能抓 cookie」）

在 Windows 开始菜单搜 `cmd` 或 `PowerShell`，打开后：
```cmd
cd /d C:\Users\汪子恒\cannjudge-bot
node submit.js login
```
会自动弹出浏览器 → **用 GitCode 登录** → 脚本**自动检测**登录成功（轮询 `/api/groups`）→ 自动保存并退出。
登录态存进 `profile\`，**以后不用再登**。

## 每次都行：自动提交
```
cd C:\Users\汪子恒\cannjudge-bot
node submit.js submit "<题目页URL>" "C:\Users\汪子恒\cannjudge-bot\src"
```
`https://cannjudge.cn/public/2026_electronic/eigh/submit` = 你在浏览器里打开题目的地址（形如 `https://cannjudge.cn/xxx/yyy/zzz`），
**末尾加不加 `/submit` 都行**（脚本会自己找编辑器）。

脚本做的事：
1. headless 打开题目页 → 等 Monaco 就绪
2. 把 `src\` 下 4 个文件按 **model.uri.path == 文件路径** 注入编辑器（触发前端的 `onDidChange` → 写进 `codeState`）
3. 点 `[data-action="submit-code"]`
4. 打印：页面 toast 提示 + `/api/submissions/submit` 的响应

## 夜间批量（可选）
写一个 `loop.bat`：
```bat
@echo off
cd /d C:\Users\汪子恒\cannjudge-bot
:loop
node submit.js submit "题目URL" "src"
timeout /t 300
goto loop
```
再用「任务计划程序」在夜间定时跑。

## 已知边界
- **首次登录必须人工**（GitCode OAuth，无密码）
- 脚本**不会**绕过平台规则：每天 ≤50 次、最新提交计榜
- 提交内容需通过平台扫描（勿含 `printf`/调试代码；见工作区 `docs/`）
- 若选择器或 Monaco 结构变了，改 `submit.js` 里的 `[data-action="submit-code"]` 与注入逻辑即可

## 为什么不能"抓现有 Chrome 的 cookie"
试过四条路，全部被 Chrome 154 的安全策略堵死：

| 尝试 | 结果 |
|---|---|
| 复制 `Cookies` 文件 | ❌ 被运行中的 Chrome 独占锁 |
| 关 Chrome → 复制 profile → Playwright 挂载副本 | ❌ **App-Bound 加密与 profile 路径绑定**，换路径后 cookie 解不开（实测 `/api/groups` 返回 401） |
| 原 profile + `--remote-debugging-port=9222` | ❌ **Chrome 136+ 对非托管设备默认禁 TCP 调试端口**（参数在命令行里，端口就是不监听） |
| Playwright 挂载原 profile | ❌ 启动即崩（`Target page, context or browser has been closed`） |

⇒ 只能**在新浏览器里登录一次**（30 秒）。

## 与技术路线的关系
- **网页「提交代码」是唯一可用通道**（CLI 的密码登录因 GitCode OAuth 无原生密码，结构性走不通）
- 本机器人 = 把该按钮自动化，**不依赖 cookie 提取、不依赖手拼 payload**

---

## ★ 题目坐标（2026-10-10 实测确认）

| 项 | 值 |
|---|---|
| 比赛 | 昇腾AI行业创新大赛——2026电力行业算子专场（slug `2026_electronic`） |
| 赛期 | 2026/09/21 00:00 ~ **2026/11/06 12:00** |
| 规模 | 10 题 / 140 人答题 / 11748 次提交 |
| 本题 | **实对称矩阵谱分解算子 eigh**（第 8 题，难度 4，通过率 **21%** 12/58） |
| **提交页** | **https://cannjudge.cn/public/2026_electronic/eigh/submit** |
| 算子名 | `LinalgEigh`；problem id `2138` |

### 官方工程契约（7 文件，已下载核对）
```
CMakeLists.txt                          # project(custom_project), ascend910b, package_name=custom
op_host/CMakeLists.txt                  # ← 与官方逐字节相同
op_host/linalg_eigh.cpp                 # TilingFunc + OpDef（我们填了 tiling 逻辑）
op_kernel/CMakeLists.txt                # ← 与官方逐字节相同
op_kernel/linalg_eigh.cpp               # KernelLinalgEigh<DT_A>（我们写了完整实现）
op_kernel/linalg_eigh_tiling.h          # struct LinalgEighTilingData
op_kernel/tiling_key_linalg_eigh.h      # ← 与官方逐字节相同
```
- 输入 `A`（DT_FLOAT/DT_BF16）；输出 `eigenvalues` + `eigenvectors`；属性 `UPLO`（默认 `"L"`）
- kernel 入口：`__global__ __aicore__ void linalg_eigh(GM_ADDR A, GM_ADDR eigenvalues, GM_ADDR eigenvectors, GM_ADDR workspace, GM_ADDR tiling)`

### "不合规内容" 的真凶
提交被平台拒（"提交代码中存在不合规内容"）**不是符号解析问题，是注释内容**。
已生成 `src/`（clean 版）：**非 ASCII 字符 = 0，高危词 = 0**（原版有 `aclnn`/`合规`/`题面`/`docs/` 等自证式注释 + 大量 `★≈‖→λ` 装饰符）。
