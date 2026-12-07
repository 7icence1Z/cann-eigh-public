# 评审任务书：CANNJudge eigh — dstedc 复刻路线可行性（重大路线决策）

## 背景
平台题：实现 eigh（实对称矩阵特征分解），判分 = `precision_ratio`（逐列符号匹配率，容差 5e-3）。
golden = `numpy.linalg.eigh`。当前进度 **4/12 case Pass**（n≤24 四 case 全 pr=1.0，平均 78.94%）。

## 本棒决定性发现（实测，非推测）
1. **numpy.linalg.eigh = LAPACK `dsyevd`**，其内部按 **SMLSIZ=25** 分岔：
   - **n ≤ 25** ⇒ `dsytrd` + **`dsteqr`** + `dorgtr`
   - **n ≥ 26** ⇒ `dsytrd` + **`dstedc`（分治）** + `dorgtr`
2. 证据（n=15/24/25/26/32/50/64 全测）：
   - `scipy.linalg.eigh(driver='ev')`（纯 dsteqr）vs numpy 反号率：n≤25 **0.0%** / n=26 **50.0%** / n=50 **53.5%**
   - 我方 dsteqr 复刻 vs `driver='ev'`：**全程 0.0%** ⇒ 我方 dsteqr 实现 100% 正确
   - `driver='evd'`（dstedc）vs numpy：**全程 0.0%** ⇒ 坐实 numpy 走 dstedc
3. **不是精度问题**：bits=53（f64 精度）在 n=50 反号率仍 53.5%（λ 差仅 1.9e-14）
4. **不是符号规范问题**：实测 numpy 输出对 3 条常见规范（max-abs 为正 / 首个非零为正 / 列和为正）满足率均 ~50%（随机）⇒ 任何后处理规范化都不可能匹配

## 结论
**要 Pass n>24 的 4 个 case（tc1/tc4/tc7/tc10），必须复刻 `dstedc` 的符号轨迹。**

## 已具备的资产
- Python 蓝本 `chain_fix.py`：已 100% 复刻 `dlarfg`/`dsteqr`/`dlaev2`/`dlasr`/`dorgtr`（含 two-float 逐位舍入 R(bits)），n≤25 与 LAPACK 零偏差
- 平台 kernel 已实现 n≤25 路径（Ascend C，two-float 48bit 模拟，AIV-only，无 double 硬件）
- 参考源码可 `web_fetch raw.githubusercontent.com/Reference-LAPACK/lapack/master/SRC/{dstedc.f,dlaed0.f,...}` 直取

## 请评审（务必给出可执行判断，2000 字内）
1. **dstedc 复刻的最小实现范围**：从 `dstedc` 到叶子，需要哪些例程？给出依赖树（dlaed0/dlaed1/dlaed2/dlaed3/dlaed4-6/dlaed7/dlaed8/dlaed9/dlaed5…），哪些可省（如 dlaed9 在特定条件下跳过）？
2. **符号轨迹的可复刻性判断**：dstedc 里哪些步骤决定列符号？（推测：dlaed2 的旋转更新 + dlaed3 的 secular 方程向量）这些步骤对浮点精度敏感程度如何（是否需要 two-float）？
3. **工作量与风险**：Python 复刻 vs Ascend C kernel 化的各自规模（行数/天）？最大的技术风险是什么？
4. **替代方案**：是否存在比"全量复刻 dstedc"更省的路径？（例如：只复刻 n=26-64 一层递归的合并 / 用不同的 deflation 顺序但符号等价 / 等等）。若有，给出判据与验证方法。
5. **验证方法**：如何在本地（零额度）判定复刻成功？（建议：与 `np.linalg.eigh` 逐列反号 = 0 作为唯一判据）

## 纪律
- 单变量 · 本地全绿 · 12 点优先（性能冻结）· 不覆盖比当前更好的分
- 输出请用简体中文，给出代码骨架（可执行）
