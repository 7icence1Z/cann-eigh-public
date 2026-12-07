# CANNLab 自动闭环

这是一个给任意 agent/终端调用的本地 CLI，不依赖 Codex。它通过独立 Chrome 的 CDP 端口控制 CANNLab WebIDE。

闭环包含：

1. 分块上传 `upload.tar.gz`；
2. 远端解包并后台运行 `remote_run.sh`；
3. 本地同时启动一个命令，用于 hostsim 回归或准备下一候选；
4. 轮询远端 `run.rc`；
5. 下载 `result.tar.gz`；
6. 调用本地 `tools/analyze_result.py`；
7. 在 `tools/cannlab-auto/state/` 保存状态，便于断点恢复。

## 前置

用仓库里的 CANNLab 启动器开启专用 Chrome：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  "D:\cann2026\CANNJudge-总库\05-真机与W15-20261019\真机环境\CANNLab-browser-launcher.ps1"
```

这个 Chrome 必须带 `--remote-debugging-port=9222`，并且在其中打开 WebIDE。它仍是普通 Chrome，只是使用独立用户目录；已经打开的普通 Chrome 进程不能事后补上 CDP 端口。

## 运行一轮

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  "D:\cann2026\tools\cannlab-auto\cannlab-auto.ps1" `
  -Action upload-run `
  -Package "D:\cann2026\upload\w38-ubcol256-clean\upload.tar.gz" `
  -RemoteRoot /mnt/workspace/w38-ubcol256-clean `
  -LocalCommand "python D:\cann2026\tools\hostsim\run.py --variant D:\cann2026\cann-eigh-w27\eigh\variants\w38-ubcol256-clean --suite"
```

真机只运行一个候选；`-LocalCommand` 在真机运行期间并行执行。本地命令可以换成下一候选的静态检查、hostsim、打包或分析脚本。

## 断点下载

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File `
  "D:\cann2026\tools\cannlab-auto\cannlab-auto.ps1" `
  -Action download `
  -RemoteRoot /mnt/workspace/w38-ubcol256-clean `
  -ResultPath "D:\cann2026\upload\w38-ubcol256-clean\result.tar.gz"
```

## 重要边界

- 需要用户先登录 CANNLab，并打开带 CDP 的专用 Chrome；脚本不保存、不读取账号密码。
- 远端终端输入偶尔会失效，脚本会自动新建终端并重试。
- 本脚本不自动提交 CANNJudge 排行榜；真机运行和排行榜提交是两个独立额度系统。
- `RemoteRoot` 建议每个候选使用独立目录，避免结果文件互相覆盖。

---

# 终端运维陷阱（2026-11-03 实战总结，务必先读这一节）

## 1. ★★★★★ 「终端死了」里有一半其实是停在 `>` 续行提示符

**症状**：`cdp2.js send` 正常打印 `SENT=<长度>`、`focus` 也返回 `focused`，
但远端文件一个都没变；`read` 一个刚写过的路径返回 404。

**真因**：上一个会话留下一个**未闭合的复合命令**（实测是 `{ for b in 1 2 4 8; do echo @@`，
少了 `done }`）。bash 于是停在 PS2 续行提示符 `>`，之后插进去的**每一条命令都被当成续行内容吞掉**，
连 `pkill` 都没执行 —— 所以「杀掉卡住的脚本」这类动作会静默失效，然后你以为是终端坏了。

**判据**：截图看提示符。正常是 `developer@<host>:<dir>$`，卡住时是 `>`。
（`cdpraw.js --shot x.png` 截图，`read_image` 看。）

**修法**：先发 Ctrl+C 打断续行，再发一条最简命令验证。

```powershell
node cdp2.js keys --target $ws --combo ctrl+c
node cdp2.js send --target $ws --text 'echo OK > /tmp/t.txt'
```

**结论：任何「终端没反应」的排查，第一步永远是 Ctrl+C，不是重启浏览器。**

## 2. `read` / `download` 不走终端，走 HTTP

`cdp.js read --path <远端路径>` 是用页面里的 `fetch` 打
`https://127.0.0.1/<oss-hash>/vscode-remote-resource?path=...`（见 `cdp.js:110-121`）。
所以**终端完全卡死时读文件依然有效** —— 这是判断「是终端坏了还是整页坏了」的干净探针：
`read` 能读 ⇒ 只有输入通道坏；`read` 也超时 ⇒ 渲染进程卡了，才考虑重载/重启。

## 3. 长命令、含双引号的命令会被 PowerShell 吃坏

`node cdp2.js send --text '{ echo "DATE=$(date)" }'` 实测只送进去 18 个字符 ——
PowerShell 传给原生程序时对嵌入的 `"` 处理有坑。

**铁律**：远端命令里**只用单引号**；需要复杂引号/多行时，**把脚本写成本地文件，base64 分块送过去**：

```powershell
$b64=[Convert]::ToBase64String([IO.File]::ReadAllBytes($local))
node cdp2.js send --text 'rm -f /tmp/x.b64'
# 每块 1200 字符：
node cdp2.js send --text "printf %s <chunk> >> /tmp/x.b64"
node cdp2.js send --text 'base64 -d /tmp/x.b64 > /far/x.sh'
```

送完**必须比对 md5**（本地 `Get-FileHash` vs 远端 `md5sum`），否则可能拿到半个脚本。

## 4. 浏览器真的卡死时

`Runtime.evaluate` 与 `Page.enable` **同时**超时 ⇒ 渲染进程主线程卡了，重载没用。
`cdpraw.js` 是通用 CDP 逃生门（`--method` / `--expr` / `--shot`）。
最后手段是重启 Chrome（profile 目录持久化，cookie 不丢）：

```powershell
Get-Process chrome | Stop-Process -Force
Start-Process 'C:\Program Files\Google\Chrome\Application\chrome.exe' -ArgumentList @(
  '--no-proxy-server','--remote-debugging-port=9222','--remote-allow-origins=*',
  '--user-data-dir=C:\Users\Lenovo\cannlab-chrome',
  '--host-resolver-rules=MAP cdn-static.gitcode.com 119.147.111.76',
  'https://dev.gitcode.com/devdesktop/webide/instance/<id>?folder=/mnt/workspace')
```

重启后**页面 target id 会变**，所有脚本里的 `--target` 都要换成
`Invoke-RestMethod 'http://127.0.0.1:9222/json/list'` 里新的那个 page id。

## 5. 远端 `ab_kernels/` 的陷阱

`/mnt/workspace/bd20/ab_kernels/base.cpp`（349 632 B）**不是**出货版 `pkg_vT`（367 396 B）。
两者差 18 KB，n=50 实测 284 µs vs 182 µs —— 拿它当 A 臂做的 A/B **全部无效**。
出货版 vT 在远端是 `ab_kernels/w607vT.cpp`（md5 `58dcfc508c1def90dc5311b3d8998aef`）。
**任何 A/B 前先 `md5sum` 两臂并写进日志。**

## 6. `push.ps1` 会把文件落成 `<name>.py`

`w588\push.ps1` 上传后文件名固定加 `.py` 后缀，必须再 `mv` 成真名。
它内部调 `cdp.js type`，标签页失焦时会报 `Unexpected server response: 500` ——
改用上面第 3 条的 base64 分块法更稳。

## 7. ★ `build/` 目录被并发构建打掉后怎么重建（2026-11-03 实战）

**事故成因**：`pkill -f ab_gen.sh` 只杀了子进程，父脚本（如 `/tmp/run_cap.sh`）还活着，
它接着启动下一轮 `ab_gen.sh`，于是**两个 cmake 在同一个 `build/` 里互相删**，
最后 `/mnt/workspace/bd20/build` 整个消失，`test_exact`、tiling 库全没了。
**⇒ 任何情况下杀 A/B 必须连父脚本一起杀**：`pkill -f run_xxx.sh` 再 `pkill -f ab_gen.sh`，
并且在启动新一轮前 `ps -eo pid,cmd | grep -E 'ab_gen|test_exact'` 确认干净。

**重建步骤（实测有效，冷编译约 5 min）**：

```bash
cd /mnt/workspace/bd20
source /home/developer/Ascend/ascend-toolkit/set_env.sh
rm -rf build && mkdir -p build && cd build
cmake ../code -DASCEND_CANN_PACKAGE_PATH=/home/developer/Ascend/cann-9.0.0 \
              -DASCEND_COMPUTE_UNIT=ascend910b
cd .. && cmake --build build -j6      # ★ 必须 -j6，绝不能 -j16
```

- **`-j16` 会挂**：报 `clang frontend command failed with exit code 135`（SIGBUS），
  机器有 122 GB 内存也没用，是并行临时文件竞争。**`-j8` 是历史值，`-j6` 最稳。**
- **不要试图 `cp -a` 兄弟目录（如 `a2n200/build`）来省时间**：路径改写要 sed 40 个文件，
  而且 `kernel_meta/` 子目录对不上会报
  `unable to rename temporary '....o.tmp' to output file '....o': No such file or directory`。
  干净 configure 反而更快、更确定。
- 成功的判据三条：`RC=0`、`build/tmp/vendors/custom/op_impl/ai_core/tbe/op_tiling/lib/linux/aarch64/libcust_opmaster_rt2.0.so` 时间戳是新的、
  `build/test_exact n=16 1 12345 L 5` 打出 `[DONE] PASS`。

**`test_exact` 不随 `cmake --build` 生成**（它是宿主侧程序，历史上是手工编的，源码在
`bd20/test_aclnn.cpp`、`bd20/split_test_aclnn.cpp`、`bd20/code/test_aclnn.cpp` 三份，
`printf` 格式一致，任一份都行）。**重编命令（实测，`-I .` 不能少）**：

```bash
cd /mnt/workspace/bd20
source /home/developer/Ascend/ascend-toolkit/set_env.sh
H=$ASCEND_HOME_PATH
g++ -std=c++17 -O2 code/test_aclnn.cpp -o build/test_exact -I . -I build/include -I $H/include \
  -L build/lib -lcust_opapi -L $H/lib64 -lascendcl -lnnopbase \
  -Wl,-rpath,/mnt/workspace/bd20/build/lib -Wl,-rpath,$H/lib64 -lpthread
```

- **`-I .` 必须加**：源码里有 `#include "code/op_kernel/linalg_eigh_tiling.h"`。
- **★ 绝对不要从别的工程拷 `test_exact`。** `a2n200/build/test_exact` 能跑、能 PASS，
  但它是另一个变体（`[RESULT]` 行多 `uplo=` `garbage=` `best=` 三个字段、每轮多做活），
  实测 **n=16 报 1.095 ms，比正确的 0.063 ms 慢 17 倍**，用它做的 A/B 全部无效。
  正确二进制的判据：`[BEST] n=16 uplo=L best=0.06xx ms` 且 `[RESULT]` 行是
  `n=16 batch=1  time=0.063 ms  max|AV-VL|=...`（**没有** `uplo=`/`garbage=`）。
- `ab_gen.sh` 的 `measure()` 是用 `grep -oE 'best=[0-9.]+'` 取值的，**`best=` 只出现在
  `[BEST]` 那一行**，所以自己验证时别只 `grep RESULT`，否则会误以为字段丢了。

**没恢复好时的症状对照表**：

| 症状 | 原因 |
|---|---|
| `rc=561002` | tiling 库没装/没重建 ⇒ `build/tmp/vendors/.../libcust_opmaster_rt2.0.so` 缺失或过期 |
| `unable to rename ... .o.tmp` | `build/op_kernel/LinalgEigh_*/kernel_meta/` 目录缺失，来自不干净的树 |
| `exit code 135` (SIGBUS) | 并行度太高，降 `-j` |
| `build/test_exact: No such file` | 它是手工产物，照上面重编 |
| `MED=1.0xxx`（本该 0.06xx） | 用错了 `test_exact`（别的工程的二进制） |
