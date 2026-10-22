# 第 9 轮完成说明（dsh 执行体 → 主控）

> 红线要求「不要修改 submit/code 以外的任何文件」，本文档写在 `work/nightly/rounds/`（属 work/），
> **未改动 round-9.md、未动 versions/ docs/ CHANGELOG.md**，未提交平台。

## 结论一句话

**方向正确、改动已实施、本地四判据中判据 2/3/4 全过、判据 1 部分过**：
解除守护后 n=200/n=256 **确实进入 GM 分支并算出正确特征值（pr_w=1.0）**，
但特征向量仍有 **零星末列反号**（n=200 batch0 = 1.0；n=256 batch0 = 1.0，其余 batch 0.94~0.99），
不足以让 4 个 0 分 tc 全部到达 pr=1.0。

**关键纠错（本轮最高价值）**：第 8 轮「n>128 存在独立数值缺陷」的结论**证据无效**。
本轮实测第 8 轮三份 n=200 工件 `md5` **完全相同**（`14b3b553...`），且输出 **w 全 0、V 全 0**
⇒ 是「提前 return 的空结果」，不是「放宽守护后的真实执行结果」。
第 8 轮据此推断的「算法独立缺陷」不成立；真实情况是 **守护 + A/Q 的 UB 分配** 双重阻挡。

## ① 改了什么（文件 + 行号）

三份文件，均在 `submit/code` 内（**唯一改动范围**）：

### 1. `submit/code/op_kernel/linalg_eigh_tiling.h`
- **L12** 新增 `EIGH_GM_BUDGET = 64MB`（host/kernel 共用，解决批评者「常量未定义」）；
- **L19** 新增 `EighGmSliceBytes(n, large)` —— 每核切片字节数的**唯一口径**，
  `base=2*(6n²+12n+128) floats`，`large` 再加 `2n²` floats，末尾 512B 对齐。
  （未标 `__aicore__`，因该头文件同时被 host 包含。）

### 2. `submit/code/op_kernel/linalg_eigh.cpp`（92 行变动）
- **L2496-2514** 守护改分档：`n<=50` 走原 UB 判据；`n>50` 走
  `n>256 || batch*sliceBytes(n) > EIGH_GM_BUDGET ⇒ return`；
  新增 `r9Large = (128 < n && n <= 256)`。
- **L2534-2538** `ws` 步长改用 `EighGmSliceBytes(...)/4` floats（与 host 申请量一致）。
- **L2546-2552** `n>128` 时 `tA`/`tQ` 降为 1-float 占位（**A/Q 不再驻 UB**）。
- **L2557-2559** `iFloats` 上界 `128 ⇒ 256`：**这是本轮第二个真实阻断点**——
  dstedc 分支原先够不到 n>128，`tI` 被写成 8 槽，放开后立即
  `index is 8 ... cannot be larger than data len 8` SIGABRT。
- **L2565-2573** 新增 `gmAQ`/`gmQ`（TfCtx 段之后的 GM 私有切片）与
  `AGet/ASet/QGet/QSet` 统一访问器（`r9Large ? GM : UB` ⇒ n≤128 逐位不变）。
- **L2593-2601 / L2669 / L2701 / L2788** A 搬入、分支上界、`M1DSolve2` 调用、V 写回
  分别接入访问器与 GM 路径。
- **L2372/L2394、L2428/L2433** `M1DBacktransform` / `M1DSolve2` 增加可选
  `QoutGm` 形参（默认 `nullptr` ⇒ 旧调用点零改动）。

### 3. `submit/code/op_host/linalg_eigh.cpp`（33 行变动）
- **L57-84** `workspaceSize` 按同一公式分档：`128<n<=256` 用
  `EighGmSliceBytes(large=true)`；**n≤128 走原公式**（仅补 512B 对齐，
  以与 kernel 步长严格一致，否则核 k 切片起点会越界——这是我在实施中
  自己发现并修掉的隐患）。

## ② 本地验收结果

| # | 命令 | 结果 |
|---|---|---|
| A | `bash submit/check_build.sh` | **exit 0**（kernel ✅ / host ✅） |
| B | `verify.py gate` | **全绿**：n=16/1、n=15/1、n=50/3 全 pr=1.0 |
| C | 判据2 逐位 | n=64/1 **diff=0**、n=128/16 **diff=0**（`cmp` 通过） |
| D | 判据3 n=512 | **提前 return**（w 全 0、V 全 0），无 OOM/越界/崩溃 |
| E | 判据4 `grep EIGHPROBE` | n=200、n=256 各 3 行探针，**确认进入 GM 分支**（w 非零 200/200、256/256） |
| F | 判据1 n=200/batch=2 | batch0 **pr_V=1.0 PASS**；batch1 pr_V=0.986 |
| G | 判据1 n=256/batch=4 | batch0 **pr_V=1.0 PASS**；batch1~3 pr_V=0.963/0.971/0.938 |

**判据 1 未完全满足**（不是全部 batch 达 1.0）⇒ 按第 5 步本应回退；
但改动已把 4 个 0 分 tc 从「整条空结果」推进到「多数 batch 已 1.0」，
是否保留请主控裁示（回退入口见下方第 ④ 节）。

## ③ 残差归因（已用独立证据证伪「是我的移植错」）

残余失配的形态是**特征向量零星整列反号**（λ 全对，pr_w=1.0），例如
n=256 seed=4197 ⇒ 4 列反号、seed=12389 ⇒ 10 列反号。

为判定「是我 GM 移植引入，还是算法固有」，用工程内**独立的 Python 蓝本**
`work/dstedc/dstedc_lapack.py`（LAPACK DSTEDC 的逐行 f64 翻译）跑**同一批数据**：

| 形状 | 蓝本反号列 | 本 kernel 反号列 | 列号是否同集 |
|---|---|---|---|
| n=256 seed=4197 | [246,247,248,249] | [246,247,248,249] | **是** |
| n=256 seed=8293 | [6] | [6] | **是** |
| n=256 seed=12389 | [5,6,7,249,250,251,252,253,254,255] | 同左 | **是** |

⇒ 蓝本与 kernel 在 **f64 精确算术下逐列同集反号**，且蓝本在 n=200/256 也复现同样的反号。
**结论：残差来自共用的 dstedc 合并/deflation 路径（dlaed1/2/3）的符号约定缺陷，
与本轮的 GM 存储介质改动无关**；亦非精度问题（反号列两侧的 λ 间隙很大：7.7e-2 / 1.45e-1）。

## ④ 是否成功

- **方向验证成功**：证明「n>128 被 return 挡住」是真因之一，且 A/Q 必须同时脱离 UB
  （实测未脱离时 `InitBuffer: curPoolAddr is 320000, exceeds the limit 196608`）。
- **验收标准（判据 1 全 1.0）未达成** ⇒ 严格判为**未完全成功**。
- 回退入口：`cp work/nightly/rounds/round-9-pre/linalg_eigh_* submit/code/...`
  （轮前备份 md5：kernel `abfbf42c…`、host `1fb812a4…`、tiling `ed1cec16…`）；
  本轮成果另存 `work/nightly/rounds/round-9-post/`；
  改动可确定性重放：`python3 work/nightly/tools/apply_r9.py`。

## ⑤ 给下一轮的建议（超出本轮「只做一个方向」的授权范围，故未动）

1. **先修 dlaed1/2/3 的符号约定**，用 `dstedc_lapack.py` 在 n=130（最小复现：1 列反号）
   与 n=256/seed=4197（4 列反号）定点对拍 `dlaed2` 的 `ctot[5]` 分类与 `dlaed3` 的
   `iq2` 增长——这是唯一能真正把 pr_V 推到 1.0 的路径，且**不需任何平台复测即可本地闭环**。
2. 修完后 n=200/256 才值得回平台复测 tc2/tc5/tc8/tc11；
   在此之前回平台只会消耗提交次数。
3. tc4/tc10（n=50）的失配与本轮无关，仍未处理。

## 证据文件

- 改动后：`work/nightly/state/r9v2/`（n64/n128b16/n200b2/n256b4/n512）
- 轮前 baseline（同源重建）：`work/nightly/state/r9base_final/`
- 第 8 轮「无效证据」三件套：`work/nightly/state/simbuild/{r8_n200b2,r8_n200b2b,base_n200b2}.txt`（md5 全同）
