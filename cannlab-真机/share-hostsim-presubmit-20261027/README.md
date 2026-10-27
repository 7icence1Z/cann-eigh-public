# hostsim + presubmit 借用包（2026-10-27）

把 AscendC eigh 变体的 `linalg_eigh.cpp` **原样**用 g++ 编到 PC 上跑，与 `numpy/scipy` 对拍；
再用一条命令跑三项提交前门禁。**不联网、不占 CANNJudge 提交配额**，单点/全套都在本地秒~分钟级。

来源：`D:\cann2026\tools\hostsim`（仿真器）+ `D:\cann2026\work\w95\presubmit.py`（门禁）。
这个包是用**同一份文件**打的，只把两处硬编码路径改成"先环境变量、再相对目录、最后本机老路径"，
其余逐字节相同，所以你在自己机器上跑出来的判定和本机一致。

---

## 1. 环境要求

| 项 | 要求 | 本机实测 |
|---|---|---|
| 编译器 | MinGW-w64 g++，要支持 `-std=c++17 -pthread -static` | g++ 15.2.0（`C:\mingw64\bin\g++.exe`） |
| Python | 3.10+ | 3.14.5 |
| 库 | numpy + scipy | numpy 2.5.3 / scipy 1.18.1 |
| 控制台 | 设 `PYTHONUTF8=1`，否则 Windows GBK 下中文输出/重定向会报错 | — |

编译器解析顺序：`CXX` 环境变量 → PATH 上的 `g++` → `C:\mingw64\bin\g++.exe`。
装在别处就 `set CXX=D:\msys64\mingw64\bin\g++.exe`。
如果链接阶段报 `-static` 相关错误，把 `hostsim\run.py` 编译命令里的 `-static` 删掉即可（只是慢一点，带了一堆 DLL 依赖）。

```powershell
$env:PYTHONUTF8=1; $env:PYTHONIOENCODING='utf-8'
```

---

## 2. 目录结构

```
share-hostsim-presubmit-20261027\
├─ hostsim\                       # 仿真器（拷贝时保持这个相对位置）
│  ├─ run.py                      # 驱动：编译 + 跑 12 case + 打分
│  ├─ host_main.cpp               # 主机侧 main：造矩阵 / 填 tiling / 落盘 A,W,V
│  ├─ kernel_operator.h           # AscendC 替身（LocalTensor/GlobalTensor/DataCopyPad/TBuf/SetFlag…）
│  ├─ ascendc\host_api\tiling\template_argument.h   # 变体头文件 include 它，**漏了必编译失败**
│  ├─ judge.py                    # 可选：按题面三项指标（λ/正交/重构）判分
│  └─ bench.py                    # 可选：内核净计时（排除 Python 与编译开销）
├─ presubmit\                     # 门禁（必须和 hostsim\ 平级）
│  ├─ presubmit.py                # 三项门禁一条命令
│  └─ devcheck.py                 # 设备侧禁用构造静态检查
├─ demo-variant\                  # 示范变体（W353，平台 12/12 的那一版），只用于验证环境
└─ README.md
```

`hostsim\` **必须**能找到 `presubmit\`（默认找 `..\hostsim`），或者用 `EIGH_HOSTSIM` 指定绝对路径：

```powershell
$env:EIGH_HOSTSIM='D:\somewhere\share-hostsim-presubmit-20261027\hostsim'
```

首次运行会在 `hostsim\.cache\` 下生成 `hostsim_<签名>.exe`（约 750 KB/个）。
**拷贝时不要带 `.cache\` 和 `__pycache__\`**：exe 与本机 g++ 绑定，换机器必须重编；包里已清掉。

---

## 3. 三步上手

```powershell
cd <包根>\hostsim

# ① 12 个 case 的本地记分表（最常用）
python run.py --variant ..\demo-variant --suite

# ② 单点：n=200, batch=2, uplo=1, mode=0(随机) / 1(聚集谱) / 2(病态)
python run.py --variant ..\demo-variant --n 200 --batch 2 --uplo 1 --mode 0

# ③ 门禁（三项缺一不可，退出码 0 才算过）
cd ..
python presubmit\presubmit.py demo-variant --expect=12 --expect-plat=8
```

变体目录里给的 `--variant` 既可以是绝对路径，也可以相对当前工作目录。

### 变体目录的形态要求（**最容易踩**）

`run.py` 只看这两个位置：`<变体>\linalg_eigh.cpp`、`<变体>\linalg_eigh_tiling.h`、
`<变体>\tiling_key_linalg_eigh.h`，**必须是平铺的**。
提交骨架是 `op_kernel\` 子目录形态，所以要平铺一份出来再指过去：

```powershell
mkdir work\w353-flat
copy <best-submit>\op_kernel\linalg_eigh.cpp,<best-submit>\op_kernel\linalg_eigh_tiling.h,<best-submit>\op_kernel\tiling_key_linalg_eigh.h work\w353-flat\
python run.py --variant work\w353-flat --suite
```

`op_host_linalg_eigh.cpp`（host 侧 tiling）不用给 hostsim，它不参与仿真。

---

## 4. 输出怎么读

```
 tc    n  bt uplo | pr_raw  pr_sign    lam_err      orth     recon fin | 判定  最差 batch/坏列数
  2   64   1    1 | 0.9998   1.00000   1.0e-07   2.1e-06   3.0e-07 yes | PASS
合计: 题面判据 12/12 PASS ；平台代理(逐元素带符号) 8/12 PASS
```

| 列 | 含义 | 判据 |
|---|---|---|
| `pr_raw` | 逐元素 `isclose(rtol=atol=5e-3)`，**不**归一化列符号 | 平台代理口径，`1.0` 才算 Pass（整列符号反照样扣分） |
| `pr_sign` | 每列按 `dot<0` 翻符号后再比 | **只看数值精度**，`1.0` 也可能 `pr_raw` 很低 ⇒ 别拿它当 PASS |
| `lam_err` | `max(|Δλ|/(1+|λ|))` | ≤ 1e-4 |
| `orth` | `‖QᵀQ−I‖_F` | ≤ 1e-4 |
| `recon` | `‖A_eff−QΛQᵀ‖_F/‖A_eff‖_F` | ≤ 1e-4 |
| `fin` | 输出是否全有限 | `NO` = NaN/Inf，**硬失败**（以前 NaN 会被算成"零误差"的假绿） |

"题面判据" = `fin ∧ lam_err ∧ orth ∧ recon`；"平台代理" = `fin ∧ lam_err ∧ pr_raw==1.0`。
两个数分开看，别混。

---

## 5. presubmit 的门禁语义

```
[1] devcheck   已知设备约束静态检查：文件作用域可变变量、函数内 static、new/malloc/vector/cout/printf
[2] suite      run.py --suite 的 12-case 结果，必须**达到目标**而不是"解析出数就算过"
[3] guard      n>200 裸守卫是否存在；n>256 是否被打开
退出码 0 = 本地自查通过，可交平台验证；≠ 官方编译/孪生/设备通过
```

- `--expect=N`：题面判据目标，默认 10（n>200 的 tc3/tc9 故意早退时本地最高只能 10）；打开 n=256 时显式传 `12`，并自己承担 tc3/tc9 超时连坐 tc10-12 的风险。
- `--expect-plat=N`：平台代理**下限**，默认 8。本地数据与平台数据不同族 ⇒ 只能当下限用，不能当目标。
- 运行失败数必须为 0。
- guard 的旧"uplo 分流 ⇒ n=256 安全"判定已删除：平台 tc3/tc9 的 uplo/batch 相同，**不存在任何 kernel 可见参数能把它们分开**（已两次否证）。

变体必须同时有 `linalg_eigh.cpp`；路径不存在会直接退出码 2。

---

## 6. 本地绿 ≠ 平台绿（务必先看这段）

hostsim 是**语义级**替身，不是设备模拟器。以下坑本地永远绿：

1. **workspace 申请量**：只按 userSize 申请会让 AIV 标量访问 workspace 报 `507035 vector core exception`；
   host 侧放大到 16MB+用户区就全好。仿真器只按 userSize 开 buffer，不建模这个。
   （变体若定义了 `EIGH_WS_SYS_BYTES` 宏，`host_main.cpp` 会额外开 16MB 前缀做保真。）
2. **UB 作 DMA 目标的 32B 对齐**：设备要求对齐，host 侧 `DataCopyPad` 就是 memcpy。
3. **`SetFlag/WaitFlag` 的 EVENT_ID 复用**：主机侧空操作，设备侧是真栅栏。
4. **屏障代价**不模拟；`SyncAll` 只在多核（`blocks>1`）时是真屏障。
5. **pr 绝对值不可迁移**：同一缺陷在不同数据上严重程度差很多（平台 n=64 约 6.6% 错，本地同类矩阵可到 95%）。只拿"结构对/错"下结论。
6. UB 上限仍强制 196608 B，越界立即 abort —— 这是特性。

典型反例：W364 及其祖先在 hostsim 里逐位相同，设备上 n≥64 D&C 路径整段错、n=200 直接 RE。
所以门禁过 ≠ 可以宣称平台成绩，**平台结果以用户回传为准**。

---

## 7. 可选工具

```powershell
# 按题面三项指标判分（含 garbage/laplacian/cluster 等数据家族）
python hostsim\judge.py ..\demo-variant --families random,cluster,garbage,laplacian,scaled

# 内核净计时（重复调用编好的 exe，排除 Python/编译开销）
python hostsim\bench.py ..\demo-variant 200 2 1 5     # 变体 n batch uplo reps
```

多核（`blocks=40`）压力、失效 n 扫描等脚本在原作者工作区里没随包发（依赖具体实验），需要时问我要。

---

## 8. 文件清单

见 `MANIFEST.txt`（相对路径 + 字节数 + SHA256）。9 个源文件 + 本 README。

自测结果（本机，2026-10-27）：`presubmit\presubmit.py demo-variant --expect=12 --expect-plat=8`
⇒ devcheck PASS / suite PASS（题面 12/12、平台代理 8/12）/ guard PASS。
