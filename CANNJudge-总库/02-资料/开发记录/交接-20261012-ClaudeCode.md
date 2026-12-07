# CANNJudge eigh 攻关 · 交接文档（给 Claude Code / claude-haiku-5.5）

> 出档：2026-10-12 · 上一棒：Reasonix 主会话（直接改 kernel 那棒）· 目的：把精度对齐攻关主力交给 Claude Code
> **读法建议**：先读 §0–§4（约 5 分钟），它就是你的任务书。§5 之后是坐标、纪律、坑，用到再查。

---

## 0. 30 秒速览

- 我们在打 **CANNJudge 电力专场 `linalg_eigh`**（实对称矩阵谱分解）在 **Ascend 910B** 上的实现。
- 卡点**不是性能，是精度**：特征向量与平台 golden 的**符号（列方向）**对不上 ⇒ 12/12 用例全 WA，分数 0。
- **当前状态**：符号规范已定位为 **LAPACK `dsytrd` + `dsteqr` + `dorgtr`**；其中**前两层已 100% 对齐**，**只剩第三层「Householder 回溯」未对齐**。
- **你的第一个任务**（零提交额度、可无限迭代）：**在 Python 里把整链对齐到「与 `numpy.linalg.eigh` 的列反号 = 0/n」**。对齐后再移植 kernel、提交验证。

---

## 1. 任务与口径（铁律，先记牢）

| 项 | 值 |
|---|---|
| 平台 | `cannjudge.cn`（电力专场） |
| 题目 | `linalg_eigh` — 实对称矩阵特征分解 |
| problem_id | `6ab0ff0ab0477ec41e34ea53` |
| 队伍 | **U-Illll** |
| 截止 | **2026-11-06 12:00**（预赛） |
| 提交额度 | **50 次/天**（今天已用 6 次） |
| 当前成绩 | **0/12 Pass（全 WA）**；历史最优均值 **58.35%** |

**口径**：
- 平台 `time` 字段单位 = **微秒（μs）**
- `pr` = `precision_ratio`。**已坐实（n≤24 的 case）：`pr = 完全匹配的列数 / n`**
  （实例：0.5 = 8/16、0.6667 = 10/15、0.7333 = 11/15）⇒ **要 pr=1 必须每一列都对，「全有或全无」**
- 匹配容差 `rtol=atol=5e-3`（宽松）；`error_ratio ≤ 1e-4` 是另一道阈值
- **计分门禁：12/12 Pass 才计分** ⇒ 只有 pr 全 1 才有分，部分正确 = 0

**历史最优逐位（v8 基线）**：
```
[0.625, 0.5042, 0, 0.7333, 0.5268, 0, 0.6875, 0.5511, 0, 0.6, 0.4401, 0]
均值 58.35%
```
对应 n：`[16, 32, 1, 15, 50, 1, 16, 64, 1, 15, 100, 1]`（n=1 的三个 case pr=0 是另一个问题，暂放）

---

## 2. ★ 核心结论：golden 的符号规范是什么（已坐实，别再推翻）

```python
import numpy as np, scipy.linalg as sla
wg, Vg = np.linalg.eigh(A)                      # numpy 内部 = dsyevd（dsytrd + dstedc）
w, V   = sla.eigh(A, driver='ev')               # LAPACK ev  = dsytrd + dsteqr(QL) + dorgtr
# 实测（n=8/15/16/24，f64）：λ 差 = 0.0e+00 且 列反号 = 0/n   ← 完全一致
# 而 sla.eigh(A)（默认 driver = evr） 与上面反号 44~47%     ← 曾经的错误来源
```

**⇒ 结论**：**`driver='ev'`（`dsytrd`+`dsteqr`+`dorgtr`）与 `numpy.linalg.eigh` 逐位等同**。
所以只要把这三层都复刻到位，符号应 100% 对上 —— **这就是唯一正确的目标**。

⚠️ 反面教训：早前我曾用 `sla.eigh(A)`（默认）当作 "ev"，得出"符号由 driver 决定（46%）"的错误结论。
**`scipy.linalg.eigh` 的默认 driver 是 `evr`（`?syevr`），不是 `ev`。** 引用 scipy 时**必须显式写 `driver=...`**。

---

## 3. 三层对齐进度

| # | 层 | 状态 | 证据 |
|---|---|---|---|
| ① | 三对角化（`dsytrd` / `dlarfg` 约定） | ✅ **已对齐** | 与 `lapack.dsytrd` 比：d 差 **6.2e-15**、e 差 **2.7e-15**、**符号也一致** |
| ② | 隐式 QL（`dsteqr`） | ✅ **已对齐** | 与 `lapack.dstev`（内部即 dsteqr）比：Z 逐列反号 **0/201 = 0.0%**，λ 差 7.55e-15 |
| ③ | **Householder 回溯（`dorgtr`）** | ❌ **未对齐** | Python 整链仍差 **~50%**；且回溯的 Q 构造数值爆炸 `‖A − QTQᵀ‖ = 1.6e7` |

**`dsteqr` 对齐时踩出的三处根因（已修，供你参考同类问题）**：
1. `dlartg`：**`C = |F|/d ≥ 0`，但 `S = G/R` 是带符号的**（旧实现把 S 也取成 `|G|/d` ⇒ 符号丢失）
2. ★ **QL 存 `-S`、QR 存 `+S`**（旧实现统一成一个符号 ⇒ **块方向不同时必错**）—— 这是主因
3. `dlaev2` 的 `SGN1 == SGN2` 交换**必须保留**（去掉则差 7%）

**`dsteqr` 的四大结构（旧实现全错，值得记住）**：
- **分块**：从 `L1` 出发找第一个满足 `|e(m)|² ≤ eps²·|d(m)|·|d(m+1)| + safmin` 的 `M` ⇒ 块 `[L1, M]`
- **QL/QR 选择**：`if |d(LEND)| < |d(L)|: 交换 L 与 LEND` ⇒ **从对角元较小的一端开始消**
- **2×2 块**直接调 `dlaev2`（不走迭代）
- **旋转保存后统一应用**：`DLASR('R','V', direct)`，QL 用 `'B'`（从右往左）、QR 用 `'F'`（从左往右）

---

## 4. ★ 你的第一个任务（唯一优先级 · 零提交额度）

### 目标
在 Python 端把**整链**对齐到 **与 `numpy.linalg.eigh` 的列反号 = 0/n**（n = 8/15/16/24 各若干随机矩阵）。

```
我的三对角化 + 我的 dsteqr + 我的回溯  →  反号 0/n（且 λ 差 < 1e-12）
```

### 现成资产（已写好，直接改）
**`Desktop/CANNJudge-总库/01-核心资产/eigh工程/work/householder/tmp-rescue-20261012/analysis/dsteqr_final_lapack-convention.py`**

含：`mk_R(bits)`（可控精度 round）· `dlartg` · `dlaev2` · `dlasr` · **`dsteqr`（已验证 0/201）** · `tridiag` · `solve_full`（整链）· `main`（整链 + 精度扫描）
跑法：`/home/wzh/go/cannjudge/pyvenv/bin/python <该文件>`

### 已知现象（我做到这里停下了）
- `solve_full` 的 **λ 正确**（1e-14 级）但**符号差 ~50%**
- 诊断代码 `my_Q`（按"逐个 H 从右往左左乘"构造 Q）**数值爆炸**：`‖A − my_Q·T·my_Qᵀ‖ = 1.6e7`
  ⇒ 说明**问题在回溯实现本身**（不是符号约定，是数值就错了）

### 建议的诊断顺序（每步都落盘）
1. **确认三对角化**：`lapack.dsytrd(A, lower=1)` 取 `(c, d, e, tau)`，与你的 `tridiag` 比 `d`/`e` → 预期一致（我已验证）
2. **确认 QL**：`lapack.dstev(d, e)` 的 `Z` 与你的 `dsteqr(d, e)` 比 → 预期 0%（我已验证）
3. **反推真实 Q**：因为 `V = Q·Z` 且 `Z` 正交 ⇒ **`Q_true = numpy_V @ Z_my.T`**；验证 `‖A − Q_true·T·Q_trueᵀ‖ ≈ 1e-15`
4. **修你的 Q 构造**：直到 `‖A − my_Q·T·my_Qᵀ‖ < 1e-13` **且** `my_Q` 与 `Q_true` 列反号 = 0
5. **验证整链**：`solve_full` 与 numpy 反号 = 0/n

### 我的怀疑点（未及验证，供你起步）
- `tridiag` 里 `W[beg][k]` 在循环末尾被**覆写成 `alpha`**（大数）⇒ 若你在构造 Q 时误取该元素会爆炸；`v[0] = 1` 是**隐含约定**，只能从 `beg+1` 开始取 `W[i][k]`
- 反射子形式应为 **`H = I − τ·v·vᵀ`**（`v[0]=1`，`τ = tau[k]`）；检查 `tau` 的索引与值域（`k = 0..n-3`）
- 反射子**作用的行范围**是 `[beg, n-1]`（`beg = k+1`），别写成整个矩阵
- **注意**：LAPACK 的 `dorgtr` 内部按分块生成，但**数学结果等价于 `Q = H(1)·H(2)···H(n-2)`**；若你的"逐次累乘"结果不对，先怀疑 **v 的提取**与**反射子形式**，而不是这个等价式本身

### ⚠️ 拿到 0% 之前，不要动 kernel
理由：kernel 编译-提交-判分一轮 ~15 分钟且消耗额度；Python 迭代一轮 ~5 秒。**先在 Python 里把约定钉死**。

---

## 5. 第二阶段：移植回溯到 kernel

### 目标文件
`/mnt/c/Users/汪子恒/cannjudge-bot/src/op_kernel/linalg_eigh.cpp`
（当前 = **M1-DSTEQR 版**，664 行，md5 `dc9d9e8e0201bcdeb264e56265ca062a`）

### 定位
搜 `// 相位 + Householder 回溯`（在 `M1Solve()` 尾部）。现状：
- 用 `ph[]`（相位链）乘 Q 后**逆序**应用各 step 的反射子
- ⚠️ 在 M1-DSTEQR 版里**相位链已改为恒等（`ph ≡ 1`）**，因为 `dsteqr` 直接处理**带符号**的 `e`（不再像 cheevj 那样取正 + 记相位）

### 流程（一步都别跳）
```bash
SRC=/mnt/c/Users/汪子恒/cannjudge-bot/src/op_kernel
cp $SRC/linalg_eigh.cpp $SRC/linalg_eigh.cpp.bak-$(date +%Y%m%d-%H%M)   # ① 先备份
# ② 改回溯
cd /home/wzh/go/cannjudge/eigh && bash submit/check_build.sh             # ③ 必须 kernel ✅ + host ✅
cd /home/wzh/go/cannjudge/workflow-v1/scripts && bash submit.sh --tag <tag>   # ④ 提交
bash pull-results.sh 1                                                    # ⑤ 读逐 case 结果
```
**单变量纪律**：本阶段**只改回溯**，其它一律不动。

### 判读标准
| 现象 | 含义 |
|---|---|
| n≤24 四个 case（c0/c3/c6/c9）pr **→ 1.0** | ✅ 三层齐活，n≤24 解决；转攻 n>24 |
| 四个 case pr 有变化但未到 1.0 | 约定还差一层（回来继续 Python 对齐） |
| n>24 六个 case **逐位不变** | ✓ 单变量控制成立（预期如此） |

---

## 6. 环境与命令（可直接复制）

```bash
# ── 工作区 ──
cd /home/wzh/go/cannjudge/eigh                       # 工程根（可写；含 versions/、submit/）
SRC=/mnt/c/Users/汪子恒/cannjudge-bot/src           # 提交源（3 个文件）

# ── 本地编译检查（提交前必过）──
cd /home/wzh/go/cannjudge/eigh && bash submit/check_build.sh
#   期望：✅ kernel 语法 OK  +  ✅ host 语法 OK

# ── 打包 + 提交 + 读结果 ──
cd /home/wzh/go/cannjudge/workflow-v1/scripts
bash submit.sh --tag <tag>          # 注入 3 文件 + POST（body ~70KB）
bash pull-results.sh 1              # 读最近 1 次提交的逐 case 明细
bash pull-results.sh 3              # 读最近 3 次

# ── Python（★ 系统 python3 无 numpy！必须用下面这个）──
/home/wzh/go/cannjudge/pyvenv/bin/python <script>
#   环境：numpy 2.5.3 / scipy 1.18.1
```

**提交链健康状态**：`submit.sh` 已修好曾经的 413 问题（剪贴板粘贴 + 动态等待 + **双向校验** + 失败即 `exit(2)` 不提交）。
若看到 `[MISMATCH] ... ❌ 注入校验失败 ⇒ 中止提交`，说明注入失败**没提交**，重跑即可。

---

## 7. 硬纪律（红线，违一条即白干）

1. **先 Pass 后性能** —— pr < 1 时**禁止**做任何性能优化与性能对比
2. **单变量** —— 一次只改一处；`n>24` 走 v8 Jacobi 路径、**保护 `return` 永不删**
3. **每版必留备份 + 在总库 `CHANGELOG.md` 追加条目**（版本/时间/提交ID/变更/结果）
4. **本地全绿才提交**（kernel + host 双 ✅）
5. **AI Core 硬禁 double**：`error: double precision operation is not allowed in aicore function`
   —— 唯一绕过手段是 two-float（但**只提精度不解决符号**，见 §8）
6. **不覆盖比当前更好的分**（历史最优 58.35%）
7. **敏感零明文**：密钥/凭据/cookie 不进任何文档与提交
8. **会话 ≥2h 必须写交接文档**

---

## 8. 已排除路径（全是实测，别重走）

| 路径 | 结果 |
|---|---|
| ❌ 换成 NR 风格 QL（M1 / M1-TF） | 平台 pr **不升**（约定 ≠ LAPACK ⇒ 符号错） |
| ❌ 仅提高内部精度（24bit → 48bit two-float） | **对符号无效**：平台实测 **48bit ≡ 24bit**；本地 bits 扫描 53→24 反号率 56%→50%（几乎不变） |
| ❌ double 直接实现（提交 `6acc21b3`） | **12/12 Compile Error**（AI Core 硬件禁 double） |
| ❌ 事后符号规范化（试过 3 条规则） | 全败 ⇒ 符号必须由**算法自然产生** |
| ❌ 输出布局转置（提交 `6acc2052`） | 暴跌（pr 0.0391 → 自洽验证"列存"布局正确） |
| ❌ 参考 `scipy.linalg.eigh` 默认 driver | **默认是 `evr` 不是 `ev`** ⇒ 曾据此得出错误的"46% driver 决定论" |
| ⚠️ 官方 / 他人实数 eigh 实现 | 403 / 生态空白（无现成可抄） |

**最新一次实验（M1-DSTEQR，提交 `6acc3c45694b590c3c983aba`）的经验**：
把 kernel 的 QL 换成严格 LAPACK `dsteqr` 后，**n≤24 的 pr 有变化但未跃升**：

| case | n | v8 基线 | M1-DSTEQR | Δ |
|---|---|---|---|---|
| c0 | 16 | 0.6250 | **0.5000** | −0.1250 |
| c3 | 15 | 0.7333 | **0.7333** | 0（M1/M1-TF 曾掉到 0.4，本版**保住**） |
| c6 | 16 | 0.6875 | **0.5000** | −0.1875 |
| c9 | 15 | 0.6000 | **0.6667** | **+0.0667 ↑** |
| c1/c4/c7/c10 | 32/50/64/100 | — | **逐位不变** | 0（单变量 ✓） |

均值 58.35% → 55.28%。**判读：约定确实影响符号轨迹（c3 保住、c9 上升），但只对齐了一半 ⇒ 剩下的就是回溯（§3 第③层）。**

---

## 9. 坑清单

| 坑 | 说明 |
|---|---|
| **系统 `python3` 无 numpy** | 必须用 `/home/wzh/go/cannjudge/pyvenv/bin/python` |
| `submit2.js` 注入静默失败 | 曾致 413（body 3.7MB）。**已修**：剪贴板粘贴 + 动态等待 + 双向长度校验 + 失败即 `exit(2)` 中止 |
| 平台提交限流 | 偶发 `429`，等 ~20s 重试 |
| `~/.reasonix-local/.env` 是 `/dev/null` 设备节点 | bwrap 沙箱有意屏蔽（防 agent 读 key）；拉起子会话需用**临时 home**（见 autoloop 脚本） |
| UB 尺寸上限 | `n>156` 有保护 `return`；`n≤24` 走 M1 路径、`n>24` 走 v8 Jacobi |
| 子会话 `reasonix run` 是"一次性任务" | 一轮跑完即退出（~9 分钟/32 步），不是常驻 ⇒ 别把它当守护进程 |
| 合规 | **参考思路 OK，抄代码 / 调接口违规** |
| 中文路径 | 总库路径含中文（`/mnt/c/Users/汪子恒/Desktop/...`），脚本里**记得加引号** |

---

## 10. 坐标索引

| 用途 | 路径 |
|---|---|
| **工作流钩子（必读规范）** | `Desktop/CANNJudge-工作流钩子.md`（副本：`总库/00-规范与钩子/工作流钩子.md`，两份 md5 须一致） |
| 总库根 | `/mnt/c/Users/汪子恒/Desktop/CANNJudge-总库/` |
| 提交源（3 文件） | `cannjudge-bot/src/op_host/linalg_eigh.cpp`、`src/op_kernel/linalg_eigh.cpp`、`src/op_kernel/linalg_eigh_tiling.h` |
| **当前状态与回滚** | `总库/01-核心资产/eigh工程/当前状态与回滚-20261012.md` |
| CHANGELOG（时间倒序） | `总库/CHANGELOG.md` |
| **本地校准脚本（你的起点）** | `总库/01-核心资产/eigh工程/work/householder/tmp-rescue-20261012/analysis/dsteqr_final_lapack-convention.py` |
| 符号点扫描器 | 同目录 `dsteqr_lapack-scanner.py` |
| 官方参考 cheevj（含 host 全量） | `总库/01-核心资产/官方参考-cheevj/` |
| 性能弹药库 | `总库/03-性能设计/性能设计方法集.md`（M1–M21） |
| 版本快照 | `eigh/versions/`：`v8-multicore-restore`、`vM1-n24-householder`、`vM1D-double-n24`、`v8-prehouseholder-1012` |

---

## 11. 回滚点（随时可退回安全态）

```bash
SRC=/mnt/c/Users/汪子恒/cannjudge-bot/src/op_kernel
# A. 回到 v8 基线（历史最优 58.35% 的实现）
cp $SRC/linalg_eigh.cpp.v8base-bak-20261012   $SRC/linalg_eigh.cpp
# B. 回到本次实验版（M1 + LAPACK dsteqr）
cp $SRC/linalg_eigh.cpp.m1dsteqr-20261012     $SRC/linalg_eigh.cpp
# C. double 版现场（不可提交，仅存档）
#    $SRC/linalg_eigh.cpp.m1d-double-CE-bak-20261012
```

**当前 src 状态**：B（M1-DSTEQR）。它**低于**历史最优，但保留它是为了让你在"已对齐 dsteqr"的基础上继续改回溯 —— **不必先回滚**。

---

## 12. 建议节奏（你是单会话、数十次调用）

```
阶段 A（零额度，反复迭代）  修 Python 回溯 → 整链反号 0/n
   ├─ 每步用 lapack.dsytrd / dstev 做锚点对拍
   └─ 达成判据：n=8/15/16/24 × 各 3 矩阵，反号全 0、λ 差 < 1e-12
阶段 B（1 次额度）          移植回溯 → check_build → 提交 → 读结果
阶段 C                     看 n≤24 四 case 是否 →1.0
   ├─ 是 ⇒ n≤24 证明完成，转 n>24（同法，需分块/UB 适配）
   └─ 否 ⇒ 回 Python 继续对齐（把"还差一层"定位出来）
```

**两条自保规则**：
1. **每完成一步先落盘再进下一步**（CHANGELOG + 脚本归档到总库）—— 会话可能随时断
2. **大文件别全文读**：用 `grep -n` / `rg` 定位后再 `sed -n 'a,bp'` 取片段（kernel 664 行、CHANGELOG 数千行）

---

## 13. 一句话交接

> **三层里前两层（三对角化、QL）已经和 LAPACK 一模一样了，就差最后一层「回溯」。**
> **在 Python 里把回溯对齐到「与 numpy 反号 0/n」，再移植进 kernel 提交 —— 这就是你这一棒的全部。**

---
*本档同步副本：`Desktop/CANNJudge-总库/02-资料/开发记录/交接-20261012-ClaudeCode.md`*
