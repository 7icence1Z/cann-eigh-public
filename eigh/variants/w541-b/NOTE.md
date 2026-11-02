# w525/lean4 —— 删掉 83 KB 不可达代码，把 600 秒编译预算一次腾出来

## 0. 一句话

`merge1`（= n=200 多核 + ilp1b）在真机上 **编译超时 600 秒**，榜面从 26.86 打到 0。
根因不是总量，而是里面藏着一整串**不可达的死代码**：`M1DTridiagQVec64` 及其独占的
**双浮点补偿算术库**（`QvMul` 一个函数就 58 094 B / 1 168 行 / 392 条向量指令）。
删掉它们 **−83 100 B（−21.0%）**，kernel 从 396 647 B 降到 **313 547 B**，
**比底座（385 990 B）还小 72 KB**，而 n=200 多核与 ilp1b 的收益全部保留、**逐位不变**。

## 1. 事故与三次尝试

| 尝试 | kernel 字节 | 结果 |
|---|---|---|
| `merge1` | 404 288 | **编译超时 600 s** ⇒ 榜面 26.86 → **0** |
| `lean2`（去 bf16 的 TPL + OpDef） | 396 647 | Compile Error：`The dtype size of input[0] of op LinalgEigh is 0.` |
| `lean3`（去掉 `Process()` 的重复实例化） | 396 578 | **仍然编译超时** |
| `lean4`（本包） | **313 547** | 待真机 |

**两次失败各留下一条硬结论**：
1. `ASCENDC_TPL_DATATYPE_*` 与 OpDef 的 `.DataType()` 是 **opbuild 在 host 侧**读的，
   缩到只剩 f32 它就报 dtype size 为 0 ⇒ **`tiling_key` / OpDef 那一层不能动**。
2. 把重复实例化从 2 份降到 1 份（`KernelLinalgEigh` 去模板化 + 去 `inline`）
   **没能把编译拉回 600 秒内** ⇒ **编译时间不是被「实例化份数」支配的，是被那一个巨型 TU 的绝对体量支配的。**
   ⇒ 所以唯一有效的方向是**真的少编译一些代码**。

## 2. 怎么找到那 83 KB 的

写了 `work\w525\_fncost.py` 统计每个顶层函数的源码体量（大括号配平求范围）：

| 字节 | 行数 | 函数 |
|---|---|---|
| **58 094** | **1 168** | `QvMul` |
| 36 701 | 572 | `M1DALineSolve` |
| 28 111 | 510 | `M1DN2Solve` |
| 26 132 | 594 | `M1DDlaed4` |
| 12 847 | 299 | `M1DDlaed3` |
| 9 783 | 207 | `QvSub` |
| 9 512 | 202 | `QvAdd` |

`QvMul` 比第二大函数大 3.2 倍，却是 `for`/`if`/`switch` **各 0 个**、**392 条**裸向量指令。
它开头是 `Duplicate(m[s+64], 4097.0f, 64)` —— **4097 = 2¹²+1 是 Dekker 拆分常数**
⇒ 这是一套**双浮点（补偿）算术**的全展开实现。

`QvMul/QvAdd/QvSub` 的全部调用点只在 L6884-6906，而那段位于 `M1DTridiagQVec64` 内部
⇒ **整套 Qv 只服务于它一个函数。**

## 3. `M1DTridiagQVec64` 不可达的证明（删它的依据）

唯一调用点（原 L7799）：

```cpp
if (n == 64 && nSub == 1)  M1DTridiagBulkF32(...);   // [W428] n=64 -> vectorised bulk
else if (n == 64)          M1DTridiagQVec64(...);    // ← 要求 n == 64 且 nSub != 1
else                       M1DTridiagQ(...);
```

* `nSub` 全文件只有一处赋值：`nSub = parOk ? (blkNum / batch) : 1`。
* `parOk = n2Ub && (batch >= 1) && (blkNum >= batch) && ((blkNum % batch) == 0) && ((blkNum / batch) >= 2)`
* `n2Ub = kN200Ub && (n > kSmallUbMaxN) && (n <= kN200UbMaxN) && ...`，其中 **`kSmallUbMaxN == 64`**。

⇒ **n == 64 时 `n > 64` 为假 ⇒ `n2Ub` 为假 ⇒ `parOk` 为假 ⇒ `nSub == 1`。**
⇒ 「`n == 64` 且 `nSub != 1`」恒假 ⇒ `M1DTridiagQVec64` **永不执行**。
反过来也自洽：`nSub != 1` 只可能出现在 `parOk` 为真的 `64 < n <= 200`，那里 n 不可能是 64。

**这个判断之前被我保守地放过了**（`mk_lean1.py` 的注释里写着「'永不可达'依赖运行期不变式
而不是语法，留着更稳」）。代价就是这 83 KB 把编译时间顶过了 600 秒。**教训：不可达的
死代码不是免费的 —— 它按自己的体量吃编译预算。**

## 4. 删法（`work\w525\mk_lean4.py`）

1. **精确删掉那一行 `else if(n==64)M1DTridiagQVec64(...)`**，留下合法的
   `if (...) M1DTridiagBulkF32(...); else M1DTridiagQ(...);`。
2. **级联删孤儿直到不动点**：反复扫描，凡 `__aicore__` 函数的**名字在全文件只出现 1 次**
   （定义还在、所有调用点都已消失）就删。两轮收敛：

| 轮次 | 删掉 |
|---|---|
| 1 | `M1DTridiagQVec64`（89 行） |
| 2 | `QvMul`(1168) `QvSub`(207) `QvAdd`(202) `QvBroadcast` `QvLaneSet` `QvLaneGet` `QvMatrixSet` `QvMatrixGet` `QvColumnWrite` `QvColumnRead` |

共 **11 个函数 / 83 100 B / 21.0%**。`mk_lean1` 只跑了一轮，所以漏了这一整串；这里跑到不动点。

脚本内置双向自检：`QvMul/QvAdd/QvSub/M1DTridiagQVec64` **必须消失**；
`M1DTridiagBulkF32/M1DTridiagQ/M1DALineSolve/M1DN2Solve/M1DDlaed0/M1DTridiagPar/M1DDlaed4/M1DDsteqr/tf_get/tf_set`
**必须还在**。（`M1DEighMain` 这个名字我早前笔记里记错了，本文件里根本不存在 —— 已换成真实存在的守护名。）

## 5. 本包保留了什么（这是它值得提交的原因）

`lean4` 是从 `merge1` 派生下来再删死代码，所以 **= n=200 多核 + ilp1b + 去死代码**：

| 项 | 证据（本包内实测） |
|---|---|
| n=200 多核（1.87×） | `SyncAll` ×5、`gmZs` ×9、`parOk` ×11、`KERNEL_TASK_TYPE(` ×3；host `kind=(n>64)`、`parWide=(n>64 && n<=200)`、`SetBlockDim(num_cores_aiv)`、`SetScheduleMode(1)` |
| ilp1b 别名修复 | L4041-4042 `AscendC::Muls(Sm[CU], Z[L * pad], 1.0f, np); LocalTensor<float> cur = Sm[CU];`（底座 L4124 仍是 `cur = Z[L * pad]`）|
| 13 个死函数已删（来自 lean1） | 见 `mk_lean1.py` / `LEAN_REPORT.txt` |

## 6. 验证

| 项 | 结果 |
|---|---|
| `--suite`（blocks=1） | **12/12 PASS**，`pr_sign` 全 1.00000 |
| `--blocks 40 --suite` | **12/12 PASS**，逐行指标与 blocks=1 完全一致 |
| 逐字节对拍 | **12/12 case 逐位相同**（`ΔW位=0 / ΔV位=0 / λrelerr=0 / ‖ΔP‖_F=0`）|

`lam_err` 3.38e-07~2.80e-06、`orth` 2.12e-06~2.88e-05、`recon` 7.09e-07~2.70e-06，
与 merge1 逐项相同 ⇒ **删的 83 KB 没有碰到任何一次浮点运算**。

**这次的可信度最高**：改动是普通 C++（本地 g++ 真编译），且有**静态不可达证明** +
**12 格逐位对拍** 双重保证。前两次失败都是「本地看不见」（TPL 在 hostsim 里是空宏）。

## 7. 期望

| 项 | 数值 |
|---|---|
| kernel | 396 647 → **313 547 B**（连底座 385 990 B 都比它大 72 443 B） |
| 编译时间 | 比**能编过**的底座还少 72 KB 代码、少 11 个函数（含一个 1 168 行的） |
| n=200 两格 | 15 022 → 约 **8 000 µs**（1.87×，见 `work\w525\n200mc\NOTE.md`）|
| 预计榜面 | **≈ 27.4 ~ 27.5**，排名回到第 4 |

## 8. 剩余风险

1. **编译时间仍无法本地实测**（本机全盘无 `ccec`/`bisheng`，无 `ASCEND_HOME`）。
   但这次是**净减 72 KB、净减 11 个函数**，方向与之前三次都相反：那三次都是在已知能吃满
   600 秒的体量上继续加，这次是往下砍到比历史最大 Pass 包（389 752 B）还小 76 KB。
2. 若 `lean4` 仍超时，则说明 600 秒的瓶颈与 TU 体量无关（例如 opbuild 阶段固定开销），
   那时的正确动作是**退回逐字节相同的 `ilp1b`（387 249 B，已被真机证明 Pass，26.86）**止损。
3. `parWide`（n=65..200）依赖 P1/P2/P4，已由金丝雀-4（`6ae48bdc`）真机证明。

## 9. 复现

```powershell
Set-Location D:\cann2026
py -3 work\w525\mk_lean1.py    # merge1 -> lean1（删 13 个零引用死函数）
py -3 work\w525\mk_lean4.py    # lean1 -> lean4（删不可达 M1DTridiagQVec64 + 级联孤儿）
py -3 work\w525\_fncost.py     # 复查各函数体量
py -3 tools\hostsim\run.py --variant D:\cann2026\work\w525\lean4 --suite
py -3 tools\hostsim\run.py --variant D:\cann2026\work\w525\lean4 --blocks 40 --suite
py -3 work\w525\_prof\bitexact.py dump var D:\cann2026\work\w525\lean4
py -3 work\w525\_prof\bitexact.py cmp
```
