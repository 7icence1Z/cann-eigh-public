# tools/ — 提交前静态体检 + 蓝本对拍台 + 上机闭环

四个**零额度**工具 + 一套上机模板：不提交、不联网（除上机那次）、不碰平台，只在本机跑。
放在工作区根（`D:\cann2026\tools\`），没进 `cann-eigh` 仓库；要入库就整体拷到 `cann-eigh/tools/`。

```
tools/
├── static_check.py      # 体检提交面四文件：UB 预算 / 保护 return / 内容扫描 / 快照
├── blueprint_bench.py   # 平台 pr 口径的本地对拍台（蓝本 vs numpy.linalg.eigh）
├── pack_upload.py       # 上机包：装配 → 门禁 → tar.gz + MANIFEST（一条命令）
├── analyze_result.py    # 下载回来的 result.tar.gz → 一句人话 + 下一步
├── templates/remote_run.sh          # 远端作业单（pack_upload 会塞进包里）
├── harness/10-msopst-introspect.sh  # 只探测 msopst 接口，不猜 json
└── README.md
```

环境：Python 3.14 + numpy 2.5.3 + scipy 1.18.1（本机已就绪）。四个工具都只用标准库。

---

## 上机闭环（一次性记住这三条）

```bash
# ① 本机打包（会把两个变体组装成可编译树，并先过 static_check 门禁）
python tools/pack_upload.py --tag w21-20261020 \
    --variant eigh=cann-eigh/eigh/versions/20261020-clean-noprobe \
    --skeleton eigh=cann-eigh/eigh/best-submit-6of12 \
    --variant lstsq=cann-eigh/lstsq/work/W21-V245-sanitize \
    --sym lstsq=m=512,n=256,k=4,batch=3
#    → upload/w21-20261020/upload.tar.gz（约 45 KB）+ MANIFEST.txt

# ② 上云（WebIDE 终端，逐条粘贴）
#    source /home/developer/Ascend/ascend-toolkit/set_env.sh
#    mkdir -p /mnt/workspace/w21-20261020 && cd /mnt/workspace/w21-20261020
#    （把 upload.tar.gz 拖进左侧文件树）
#    tar xzf upload.tar.gz && bash remote_run.sh 2>&1 | tee run.log
#    cat logs/build.summary          ← 一眼看成败

# ③ 下载 result.tar.gz → 本机分析
python tools/analyze_result.py result.tar.gz
#    → ✅/❌ 逐变体裁决 + 第一条 error + 下一步该改什么
```

要点的三条工程约定：

- **变体目录两种形态都吃**：完整树（自带 `CMakeLists.txt`）原样搬；扁平四件（只有 4 个源文件）借 `--skeleton` 的构建骨架，按 `op_host_xxx → op_host/xxx`、其余 `→ op_kernel/xxx` 落位。
- **打包先过门禁**：`static_check.py` 有阻断就**拒绝打包**（`--no-gate` 可强行跳过）。这样"高危词/UB 越界"这类低级错永远不会烧到云上。
- **脚本强制 LF**：Windows 上写的 `.sh` 一律转成 LF 并置 755，避免远端 `bash: $'\r': command not found`（这类坑排查很费时间）。

`analyze_result.py` 专门治两个坑：一是"build_rc=0 但没产出 `custom_opp_*.run`"的**伪成功**；二是编译失败但日志里**没有 error 行**（子进程挂掉），它会自动贴日志尾巴。

## 一、static_check.py

回答一个问题：**"这四个文件现在提交上去，会不会立刻死？"**

| 检查 | 查什么 | 依据 |
|---|---|---|
| A. UB 预算 | 把 kernel 里真实的 `pipe.InitBuffer(...)` 表达式按 n 求值求和，和 `EIGH_UB_USABLE`（188416 B）比 | 契约 §5.1；`6n²` 段越界事故 |
| B. 保护 return | 第一个 `InitBuffer` 之前有没有"超大 n 早退"；**再检查守卫和 UB 预算是否自洽** | RE 连坐；保护 return 是保命线 |
| C. 内容扫描 | 平台拒稿高危词（`aclnn/合规/自研/绕过/规避/题面/docs//漂移/缓解/门槛/破解`）、队规禁用设施（`PRINTF/getenv`）、凭据指纹 | CHANGELOG 第十二轮（真凶是注释里的高危词） |
| D. 提交面快照 | 四份源码 md5/行数/字节，可与基线比对 | 工作规范 2（每版留档） |

```bash
# eigh（默认按平台 6 档 n = 15/16/50/64/200/256 评估）
python tools/static_check.py --dir cann-eigh/eigh/best-submit-6of12

# 某个历史版本（flat 布局也能认）
python tools/static_check.py --dir cann-eigh/eigh/versions/20261016-m2-dwfix-largen

# lstsq：UB 大小取决于 m/n/k，必须给形状
python tools/static_check.py --dir cann-eigh/lstsq/best-submit-1of12 --sym m=512,n=256,k=4,batch=3

# 提交前门禁（退出码 1 = 有阻断项；可串进脚本）
python tools/static_check.py --dir <版> --save-snapshot tools/snap/eigh.json   # 存基线
python tools/static_check.py --dir <版> --baseline tools/snap/eigh.json        # 改了哪几份
python tools/static_check.py --dir <版> --json out.json                        # 机器可读
```

**怎么读 `[B2]` 那张表**：

```
    n 准入     UB合计B    余量B   判读
   50 放行      147224     41192  OK（余 41192 B / 22%）
  200 return    320864   -132448  ★ 该 tc 直接 return（分数恒 0）
```

- `return` ⇒ 这个 case 在 kernel 里就早退了，**分数恒 0**，不是"跑得慢"。
- `放行` 且 `余量 < 0` ⇒ **守卫放行但 UB 会越界**，这是最危险的一类（编译过、跑挂、可能连坐整发）。

**局限**：这是静态估算，不是证明。它只认 `InitBuffer(name, expr)` 形式；
若 kernel 用了 `LocalMemAllocator`/手写偏移，会报"未能求值"而不是瞎猜。

---

## 二、blueprint_bench.py

回答一个问题：**"这条数值链在平台口径下能打到多少 pr？"** —— 不用发一次提交。

平台只回 `{pr, time}`，`pr` = 整矩阵逐元素 `isclose(rtol=atol=5e-3)` 匹配率，**不做逐列反号对齐**。
所以本工具用同一口径，并额外给一列 `pr_aligned`（每列整体反号后再比）：

| 现象 | 含义 | 修法 |
|---|---|---|
| `pr` 低、`pr_aligned` = 1.0 | 纯符号/排序约定问题 | 好修（对齐 LAPACK 的分块/旋转约定） |
| 两列都低 | 真数值问题 | 难修（算法级） |

```bash
# 1) 冒烟：n≤25（dsteqr 验过的域）
python tools/blueprint_bench.py --n 8,15,16,24 --seeds 2

# 2) EPS 扫描——复现「DLAMCH_E 才是符号杠杆」这类实验（0 额度）
python tools/blueprint_bench.py --sweep 2.2e-16,1e-8,1e-6,1e-5,1e-3 --n 15,16,50

# 3) 精度截断（等价于 kernel 里的 f32/48-bit 链）
python tools/blueprint_bench.py --n 16 --seeds 2 --bits 32

# 4) 病态矩阵
python tools/blueprint_bench.py --cond 1e3 --n 50 --seeds 2

# 5) 换实现（比如恢复了 dstedc 蓝本）
python tools/blueprint_bench.py --impl <dstedc_lapack.py 路径> --func solve_full --n 50 --seeds 2

# 6) 落 json，写进探索树 facts
python tools/blueprint_bench.py --json tools/out/bench-$(date +%m%d).json
```

**QA / 边界**

- 默认实现 = `chain_fix.py`（**n≤25 的 dsteqr 链**）。n>25 时工具会打印域警告——那是 dstedc 的地盘。
- `--eps` / `--sweep` 在**内存里**把 `EPS = np.finfo(np.float64).eps/2.0` 换成常量，**不改原文件**。
- 纯 Python 实现慢：n=15 ≈ 20 ms、n=50 ≈ 0.7 s、n=100 ≈ 10 s。
- 真值用 `numpy.linalg.eigh`（= LAPACK `dsyevd`，与平台 golden 同源）。
- **未收录 `dstedc_lapack.py`**：仓库里没有这个文件（只有 `chain_fix.py`）。dstedc 链的蓝本目前只存在于已关机的 WSL 工作区，建议尽快找回并入库。

---

## 三、pack_upload.py

```bash
python tools/pack_upload.py --tag <批次名> --variant NAME=DIR [--skeleton NAME=DIR] [--sym NAME=K=V,...] \
       [--harness DIR] [--no-harness] [--no-gate] [--out DIR]
```

| 参数 | 说明 |
|---|---|
| `--variant NAME=DIR` | 要打包的变体，可重复。`NAME` 就是远端 `code/<NAME>/` 的目录名 |
| `--skeleton NAME=DIR` | 扁平四件变体要借的构建骨架（提供 3 个 `CMakeLists.txt`） |
| `--sym NAME=K=V,K=V` | 传给 `static_check` 的形状，lstsq 必须给（否则 UB 估不出来） |
| `--tag` | 批次名，决定 `upload/<tag>/` 与 MANIFEST 里的远端目录名 |

产物 `upload/<tag>/`：`upload.tar.gz`、`MANIFEST.txt`（含每个文件 md5 + 要敲的命令 + 下载指引）、`pkg/`（组装后的树，本地可查）。

远端作业单 `templates/remote_run.sh` 干 6 件事：抓环境 → 逐变体 `cmake -S` → `cmake --build` → 检查 `custom_opp_*.run`（**编译成功的硬证据**）→ 摘前 40 条 error → 跑 `harness/*.sh` → `tar czf result.tar.gz logs outputs`。

改远端行为就改这个模板，不要每次手敲。

## 四、analyze_result.py

```bash
python tools/analyze_result.py result.tar.gz [--errors 3] [--tail 15] [--json out.json]
```

五段输出：环境（架构/CANN 路径/cmake/npu-smi）、逐变体裁决、失败详情（第一条 error + 上下文）、harness、下一步。退出码 0=全绿，1=有红。

专治两个坑：`build_rc=0` 但没产出 `custom_opp_*.run` 的**伪成功**；编译失败但日志里**没有 error 行**（子进程挂掉）时自动贴日志尾巴。

## 五、首跑结论（2026-10-20，只读分析，0 提交）

1. **eigh `best-submit-6of12`**：n=200/256 **被守卫挡住直接 return**，UB 合计 320864/525376 B 远超 188416 —— 那 4 个 0 分 case 是"设计内的放弃"，不是 bug。
   对比：n=50 用 147224 B（78% UB），与文档记的"≈152.7KB"吻合。
2. **eigh `versions/20261016-m2-dwfix-largen`**：n=200/256 **已经放行**（A 矩阵挪到 GM，UB 只用 7.4k/9.4k B，余量 96%）。
   ⇒ 这个版本这 4 个 case 仍是 0 分，**原因不在 UB，只在算法/时间**。这条直接排除了一个假设。
3. **lstsq `best-submit-1of12`**：归档副本里还有 **7 处 `AscendC::PRINTF`**，与台账第十轮"删净 7 处"的记录不一致（要么归档是清理前快照，要么清理没进这份文件）——**入库/提交前先核对 md5**。
4. **lstsq 没有 UB 尺寸守卫**：UB 用量随 `m/n/k` 单调增长（512×256 形状 ≈ 28.9 KB / 15%），目前平台形状安全，但扩形状/改 tile 时没有兜底。
5. **chain_fix 蓝本在 n≤25 与 `numpy.linalg.eigh` 逐位对齐**（pr=1.000000，反号 0 列）；一旦 `EPS` 变大或尾数截到 32 bit，**先垮的是列符号**（`pr` 掉到 0.47–0.57 而 `pr_aligned` 仍 1.0）。
   ⇒ 诊断平台 0.93/0.98 那两档时，先看"是不是纯符号"，别急着改算法。

6. **当日已产出两个清洗版**（同上第 3、4 条的处置）：`eigh/versions/20261020-clean-noprobe`（删 EIGHPROBE，+3/−4 行）、
   `lstsq/work/W21-V245-sanitize`（删 7 处 PRINTF + 加 UB 守卫，+27/−18 行），两者 `static_check` 全绿，
   守卫经 `m=4096,n=2048,k=8` 验证会正确早退、正常形状永不触发。

---

## 六、下一步（工具侧）

- `static_check.py` 可以再吃进 host 侧 tiling 的 `usedCores` 校验（MIX 下 `GetBlockNum()` 语义错位是已踩的坑）。
- `blueprint_bench.py` 等 `dstedc_lapack.py` 找回后，`--impl` 指过去即可直接跑 n=50/64/200 的 dstedc 对拍。
- 真机数值验证还缺一块：`msopst` 的 `-i` json 结构属 `[待现场确认]`。所以本次 harness 只做**接口探测**（`10-msopst-introspect.sh`），
  等拿到真机 `-h` 输出后再写数值 harness —— 不猜结构。
