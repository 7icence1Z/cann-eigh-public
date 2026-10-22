# C-03 · TPipe/TBuf 作用域限定到每 batch（v13-mixguard + 布局变体）

## 1. 改动摘要

- 文件：`code/op_kernel/linalg_lstsq.cpp`（仅 `Process()`；`SolveOne()` 数值路径 0 改动）
- 内容：把 `AscendC::TPipe pipe`、7 个 `TBuf<VECCALC>`（tRow/tT/tCol/tC/tV/tX/tSol）、
  7 次 `pipe.InitBuffer(...)`、7 个 `LocalTensor` 取用，整体从 `Process()` 函数体（每核一次）
  下移到 `for (uint32_t b = blk; b < mBatch; b += mUsed)` 循环体内新增的 `{ ... }` 作用域，
  每轮构造、出作用域析构；`SolveOne(b, ubRow, ...)` 在该作用域内调用。
  循环外的 `P0` / `blk >= mUsed` 提前返回 / `P1`、`P9` PRINTF 保持不变。
- 采用的方案：**首选方案（每 batch 独立作用域构造+析构）**。未出现 UB 总量超限或编译报错，
  故未启用兜底路线（循环外 TPipe + 每轮 `pipe.Reset()` / `Destroy()` 后重建）。
- diff 规模：`diff -u` 共 79 行，`+33 / -30`（纯搬家 + 注释更新，无逻辑新增）。
- 约束核对：`grep -c PRINTF code/op_kernel/linalg_lstsq.cpp` = **7**（>=7）；
  `tsum_add` / alpha / beta / 回代 / residuals 公式与基线逐字一致（diff 未触及 `SolveOne`）。

## 2. 合规

```
cd /home/wzh/go/cannjudge/lstsq && python tools/compliance_check.py <V>/code
=> rc=0，汇总：规则1 0 / 规则2 0 / 规则3 0
   ✓ 提交红线（规则1+规则2）0 违规，可提交。
```

## 3. 本地两档（/tmp/vm3-lane/build_and_check.sh <V> c03）

| lane | 参数 | 结果 |
|---|---|---|
| c03/b4 | m=16 n=8 k=4 batch=4 cores=4 | **PASS** attempt=1 wall_ms=199.1 sol_worst_rel=2.119e-06 margin=0.019 bad_sol=0 res_worst_rel=2.408e-07 margin=0.001 bad_res=0 |
| c03/b3 | m=32 n=16 k=4 batch=3 cores=3 | **PASS** attempt=1 wall_ms=398.4 sol_worst_rel=2.086e-05 margin=0.050 bad_sol=0 res_worst_rel=1.718e-07 margin=0.001 bad_res=0 |

附加（跨 batch 路径实操）：`--m=16 --n=8 --k=4 --batch=4 --cores=2`（每核 2 个 batch，
作用域重建 2 轮）→ **PASS**，`sol_worst_rel=2.119e-06 / res_worst_rel=2.408e-07`，
与同参数下 v13 基线结果逐位相同；日志可见每核 `P1 solve b=k / P9 done b=k` 成对出现两次。

## 4. 真机预期信号

- `batch > usedCores` 的用例里，每核 `P1 solve b=` / `P9 done b=` 成对出现多次，且
  不出现 `ACL_ERROR_RT_VECTOR_CORE_EXCEPTION(507035)`（原注释记载的重复 InitBuffer 症状）。
- `solution` / `residuals` 与 v13 基线逐位/同误差量级一致（预期相对误差 <= 1e-5 量级）。
- 若真机出现 UB 越界、507035，或精度相对基线退化 → 本假设（作用域重建可规避）falsified，
  应改走 `pipe.Reset()` / `Destroy()` 重建路线。

## 5. falsifies（能排除什么 / 不能排除什么）

- 本地 CPU 仿真（tikicpulib 功能仿真）对 `TPipe`/`TBuf` 生命周期不敏感：**基线**（每核构造
  一次、跨 batch 复用同一组 TBuf）在同一 `batch=4 cores=2` 配置下同样 PASS，且数值与变体
  逐位相同（`/evidence/base-b4-c2.log`）。因此本地两档 PASS **只能排除**"作用域化改动破坏
  编译/数值语义"，**不能证实也不能证伪**"跨 batch 复用 → 第二次 InitBuffer/UB 状态失效"这一
  真机行为；该假设的判定必须依赖真机 `batch > usedCores` 用例的 507035 与精度信号。
