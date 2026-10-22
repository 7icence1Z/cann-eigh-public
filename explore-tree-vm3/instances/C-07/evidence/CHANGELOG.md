# C-07 · SolveOne 拆成 3 个成员函数（CHANGELOG）

变体目录：`/tmp/vm3-C-07-lane/variant`（源：`lstsq/work/v13-mixguard/code`）

## 1. 改动摘要
- 文件：`code/op_kernel/linalg_lstsq.cpp`（351 → 405 行）
- 原 `SolveOne`（第 101–330 行，共 230 行）按 5 个语义段拆成 3 个 `__aicore__ inline` 成员函数：
  - `PhaseTranspose(b, ubRow, ubT, ubCol, ubC, ubV, ubX, ubSol)` ← 原 1) A 转置 + 2) B 转置（含 `P2`/`P3` PRINTF）
  - `PhaseQr(b, ...)` ← 原 3) Householder QR（含 `P4` PRINTF）
  - `PhaseBackSub(b, ...)` ← 原 4) 回代 + solution 写入 + 5) residuals（含 `P5` PRINTF）
  - `SolveOne` 只剩 3 行顺序调用，不再持有任何阶段局部量
- 基准地址在各自函数内用**同一公式**重算，无跨函数局部变量依赖：
  - PhaseTranspose：`atBase/at0Base/btBase/bt0Base/aInBase/bInBase`
  - PhaseQr：`atBase/btBase` + `colBytes`
  - PhaseBackSub：`atBase/at0Base/btBase/bt0Base/solBase` + `colBytes`
- 事件 ID `EVENT_ID0/1/2` 在各函数内重新定义、成对 Set/Wait（语义不变）；7 处 PRINTF 原样保留
- 未用到的 tensor 形参显式 `(void)`（与既有 `Init` 中 `(void)length;` 同风格）
- **diff 规模**：`diff -u` 共 119 行，新增 62 行 / 删除 10 行；删除项仅为原 `SolveOne` 签名 8 行 + PhaseTranspose 用不到的 `solBase`/`colBytes` 2 行，**无任何数值算法行被删改**
- 未改算法：`tsum_add`、`alpha = (a0>=0 ? -nrm : nrm)`、`beta = 2/vtv`、回代 `xj = X_j / R_jj`、residuals `Σ_{i=n}^{m-1}(B_i-Σ_j A_ij·X_jc)²`

## 2. 本地两档结果（`bash /tmp/vm3-lane/build_and_check.sh $V c07`）
| 档 | rc | 结果 |
|---|---|---|
| c07/b4 (`--m=16 --n=8 --k=4 --batch=4 --cores=4`) | 0 | `[result] attempt=1 wall_ms=211.2 sol_worst_rel=2.119e-06 margin=0.019 bad_sol=0 res_worst_rel=2.408e-07 margin=0.001 bad_res=0 => PASS` |
| c07/b3 (`--m=32 --n=16 --k=4 --batch=3 --cores=3`) | 0 | `[result] attempt=1 wall_ms=398.2 sol_worst_rel=2.086e-05 margin=0.050 bad_sol=0 res_worst_rel=1.718e-07 margin=0.001 bad_res=0 => PASS` |

合规：`compliance_check.py` rc=0，`✓ 提交红线（规则1+规则2）0 违规，可提交。`
PRINTF：`grep -c "PRINTF" code/op_kernel/linalg_lstsq.cpp` = **7**（与基线相同，未删）

## 3. 真机预期信号（若假设成立）
- 每个 batch 的 PRINTF 序列完整：`P0 → P1 → P2 → P3 → P4 → P5 → P9`，且 `b` 覆盖 `blk, blk+mUsed, ...` 全部批次（不止首个 batch）
- 第 2 个及以后 batch 的 solution / residuals 与 CPU 仿真一致（`bad_sol=0`、`bad_res=0`），不再出现"仅首个 batch 正确、第二次进入循环体后数值失效"的现象
- 无 `ACL_ERROR_RT_VECTOR_CORE_EXCEPTION(507035)` / aiCore error
- 数值与本次本地两档同量级（sol_worst_rel ~1e-6/1e-5）

## 4. falsifies
- 本地任一一档 FAIL，或合规出现规则1/规则2 违规，或 PRINTF 计数 < 7；
- **真机上拆分后仍复现"第二批起异常"**（P1..P9 在 b≥blk+mUsed 缺失或数值发散）⇒ "单函数体过大导致寄存器/栈分配在循环二次进入时失效"的假设不成立，问题不在函数体尺寸（应转向循环结构/事件同步/UB 生命周期假设）；
- 真机上拆分版与单函数版行为逐位相同且都失败 ⇒ 该改动对代码生成无影响，本假设被证伪。
