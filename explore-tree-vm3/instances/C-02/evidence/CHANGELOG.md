# C-02 CHANGELOG — SolveOne 禁用内联（noinline）

## 1. 改动摘要

基线：`/home/wzh/go/cannjudge/lstsq/work/v13-mixguard/code`（v13-mixguard）
变体：`/tmp/vm3-C-02-lane/variant/code`

唯一改动（1 文件 / +1 −1 / diff 2 行）：

```
op_kernel/linalg_lstsq.cpp:101
-    __aicore__ inline void SolveOne(uint32_t b,
+    __aicore__ __attribute__((noinline)) void SolveOne(uint32_t b,
```

- 方案：judge 第 1 条的首选方案（`__attribute__((noinline))`），**未**退化为删 `inline`。
  依据：本地 harness 编译通过、`rc=0`，无 `ignored attribute` / `error` 告警（日志仅 1 条与本次无关的
  plog 只读告警）。注意本地是 `g++ -O0` CPU 仿真（tikicpulib），**不是 ccec**；真机 ccec 是否接受
  `noinline` 属性本地无法判定，若平台编译报错，退路为 `__aicore__ void SolveOne(...)`（删 inline）。
- 数值算法零改动：`tsum_add` / `alpha` / `beta` / 回代 / `residuals` 全部未触碰，diff 仅函数签名 1 行。
- `PRINTF` 计数保持 **7**（`grep -c "PRINTF" ... = 7`，>= 7 门槛满足；未删任何调试打印）。

## 2. 本地两档结果（`/tmp/vm3-lane/c02-b4.log`、`c02-b3.log`）

| 档 | 配置 | rc | 结果 |
|---|---|---|---|
| b4 | `--m=16 --n=8 --k=4 --batch=4 --cores=4` | 0 | `sol_worst_rel=2.119e-06 bad_sol=0 res_worst_rel=2.408e-07 bad_res=0 => PASS` |
| b3 | `--m=32 --n=16 --k=4 --batch=3 --cores=3` | 0 | `sol_worst_rel=2.086e-05 bad_sol=0 res_worst_rel=1.718e-07 bad_res=0 => PASS` |

合规门禁：`compliance_check.py` 退出码 0，输出含「提交红线（规则1+规则2）0 违规」。

## 3. 真机预期信号

- 编译期：ccec 不报 `__attribute__` 语法错误；若报错，根因即为属性不被 tikcpp 支持，改用删 `inline` 方案重跑。
- 运行期：`P0`/`P1`/`P9` 三组 PRINTF 对每个 batch 各出现 1 次，`P1 solve b=` 与 `P9 done b=` 成对、
  覆盖全部 batch 且无重复；`batch > cores` 的 case 中同一核能看到 b 递增（第二次及以后迭代）。
- 精度：solution/residuals 相对误差与 v13-mixguard 基线同量级（不因拆出独立函数帧而劣化）。
- 平台 pr：若假设成立，pr 应相对基线上升且 507035 / VECTOR_CORE_EXCEPTION 类错误消失。
- 反向风险信号：若真机出现栈溢出类错误（aicore 栈空间有限，SolveOne 拆帧后局部量大）或
  `P9` 缺项 / batch 重复，说明 noinline 引入新故障，应立即回滚到 `inline`。

## 4. falsifies（若平台 pr 不变能排除什么）

本变体与基线**只差“SolveOne 是否内联”这一点**（diff 2 行，数值代码与 PRINTF 均未动）。因此：

- 若真机 pr **不变**（或仍失败）⇒ **排除**「SolveOne 被内联进 batch 循环导致寄存器/栈分配在第二次迭代
  失效」这一根因假设。因为若内联是原因，禁止内联必然改变生成代码并应带来可观测差异。
- 若真机 pr **上升** ⇒ 支持该假设，可进一步定位为编译器内联后的寄存器压力/栈槽复用问题，
  并考虑同时检查其它被内联的大函数（`alignUp8`/`tsum_add` 之外的内联点）。
- 本变体**不能**证明的：本地 `g++ -O0` CPU 仿真不建模寄存器分配，两档亦为 `batch == cores`
  （每核恰 1 次迭代），故「第二次迭代失效」的机制在本地不可观测；本地 PASS 只证明
  「noinline 不破坏功能正确性与编译」，**不是**对假设的验证。判定的唯一有效信号是真机 pr。

## 5. 增强对照实验：batch=8 / cores=4（每核 2 次迭代）

两档 `batch == cores` 不含“第二次迭代”，故额外补一档 `--m=16 --n=8 --k=4 --batch=8 --cores=4`，
noinline 与 inline（v13-mixguard 基线）同配置各跑一次（`evidence/iter8-*.log`）：

| 变体 | rc | sol_worst_rel | res_worst_rel | P1/P9 计数 | 结果 |
|---|---|---|---|---|---|
| noinline | 0 | 9.267e-06 | 2.408e-07 | 8 / 8 | PASS |
| inline（基线） | 0 | 9.267e-06 | 2.408e-07 | 8 / 8 | PASS |

- 每核确实发生 2 次迭代：同一核日志含 `P1 solve b=1` 与 `P1 solve b=5`（step = usedCores = 4），
  全量 8 个 `P1` 与 8 个 `P9` 一一配对、无重复无缺项。
- **结论（重要，影响 verdict 解读）**：两种形态在 CPU 仿真下给**逐位相同**的结果
  （`sol_worst_rel` 完全一致），说明 `g++ -O0` 仿真对内联与否零区分力 —— 它既不能证实也不能证伪
  「内联导致第二次迭代寄存器/栈失效」。因此本地的 PASS 只覆盖“改动安全”，假设仍只能由真机 pr 判定。
