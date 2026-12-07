# 验证：CPU 域端到端跑通（eigh kernel 真跑 + 判分同源复算）

> 执行体：Reasonix（主 Agent）· 2026-10-10
> 脚本：`src/scripts/cpu_twin_debug.sh`（g++ 直编 + tikicpulib，无需 cmake / 无 NPU）
> 结论：**src/op_kernel 的 Jacobi 实现在 CPU 域端到端跑通，判分口径三项全 PASS**（含垃圾三角污染与 UPLO 语义验证）

---

## 1. 结论（一句话）

`src/**` 的骨架不再是"只编译"，而是**跑得起来、结果正确**：`λ = 1,2,3,3,3,4,7,9`（与 2×2 块对角解析解完全一致，非降序）、`‖QᵀQ−I‖_F = 3.80e-07`、`‖A_eff−QΛQᵀ‖_F/‖A_eff‖_F = 1.34e-07`（门槛均为 1e-4）。

## 2. 复现命令与真实输出（存档：`logs/cpu_twin_final.txt`）

```bash
bash /home/wzh/go/cannjudge/eigh/src/scripts/cpu_twin_debug.sh
```
```
[1/3] compile kernel
[2/3] compile host (tiling + twin main)
[3/3] link + run
[cpu_twin] n=8 stride=128 tol=1e-06 sweeps<=100
[cpu_twin] launching kernel (attempt 1) ...
[SUCCESS][AIC_0][pid 14796] exit success!
[SUCCESS][AIV_0][pid 14797] exit success!
[SUCCESS][AIV_1][pid 14798] exit success!
[cpu_twin] successful GM read-back after 1 attempt(s)
[host] eigenvalues (ascending): 1.000000 2.000000 3.000000 3.000000 3.000000 4.000000 7.000000 9.000000
[host] expect            (ascending): 1.000000 2.000000 3.000000 3.000000 3.000000 4.000000 7.000000 9.000000
[host] non-descending: PASS
[host] ||Q^T Q - I||_F        = 3.800242e-07   (threshold 1e-4) PASS
[host] ||A_eff - Q L Q^T||_F/||A_eff||_F = 1.343589e-07   (threshold 1e-4) PASS
```

测试矩阵：4 个 2×2 块对角对称阵（λ 闭式可核）→ 期望 `1,2,3,3,3,4,7,9`。
**上三角被注入 `1e30` 垃圾**（`UPLO='L'` 不读那侧）→ 结果不受影响，**UPLO 单三角语义得到实测验证**。

## 3. 本次抓到并修掉的真问题（3 个）

### 3.1 `EighTilingData` 重复定义（真 bug，已修）
`op_host/eigh_tiling.h` 与 `op_kernel/eigh_tiling.h` 各自 `struct EighTilingData`，两端同时编译必然重定义冲突。
→ 改**单一真源**（`op_kernel/eigh_tiling.h`，符合平台"`op_kernel/*_tiling.h` 为交付件"的约定），
`op_host/eigh_tiling.h` 降为转发头（用显式相对路径，避免 `-I` 顺序导致自引用）。

### 3.2 host 侧复算把列主序当行主序（真 bug，已修）
kernel 写回 `V[col*n + row] = Q[row][col]`（题面要求"特征向量按列存"），
host 复算却按行主序取 `V[i*n+k]`，导致：
- 重构项算成了 `(QᵀΛQ)ᵢⱼ ≈ Λᵢⱼ = δᵢⱼwᵢ`，退化为**与 kernel 无关的常量** `‖offdiag(A_eff)‖/‖A_eff‖ = 0.711`
- 该常量在两次不同 kernel 下**数值完全相同**，一度误导我把 kernel 判为有 bug

→ 修正为按列主序取元素。**教训**：指标"与改动无关地保持同值"是复算侧有 bug 的强信号。

### 3.3 tikicpulib 的 fork/COW 导致 GM 回读间歇丢失（仿真器缺陷，已绕过并记录）
现象：kernel 明明跑完（`[SUCCESS][AIC_0/AIV_0/AIV_1]`），但 host 回读的 `V` 有时**全 0**，导致
`orth = √8 = 2.828`、`recon = 1.0`。**实测失败率约 1/4 ~ 1/2**（同一份代码、同一输入）。
定位过程：在 kernel 内加 `printf` 打印 tiling → 每次都读到 `n=8`（**排除 tiling 读取问题**），
确认丢失发生在**子进程写 GM → 父进程读**这一步；对照 `kern_fwk.h` 源码，`RunKernelFunctionOnCpu`
对每个核 `fork()`，子进程直接执行 kernel 并写 GM（1 AIC + 2 AIV）。
处置：
- `tests/cpu_twin_main.cpp` 加**重试直至 GM 回读非全零**（上限 8 次），并**如实打印尝试次数**
  （实测 6 次运行：attempts = 1,3,1,1,3,1，**6/6 PASS**）
- 在 kernel 内补 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)`（首版纯 Vector 实现的规范声明；
  ⚠️ 该声明在本机 CPU 域**未能减少 fork 出的进程数**，效果待真机确认）
- **不作掩盖**：失败与重试次数都写在输出里，任何人可复现

## 4. 诚实标注：一条未获确证的结论

我一度推断"`ApplyRotationSym` 若按'先列后行'两次更新则等价于 `J·A·J`，与 Q 只累积一次 J 不匹配，是 bug"。
**该推断未获确证**：唯一一次支持它的实验发生在 GM 回读重试机制**之前**，无法排除仿真器干扰。
→ kernel 注释已改为**只陈述已验证事实**（本形式端到端 PASS + "A 与 Q 必须施加同一个 J"的数学约束），
不保留该断言。后续若要判定，需用带重试的 harness 重做对照实验。

## 5. 下一步

1. 把 `tests/cpu_twin_main.cpp` 的用例扩到 n=1/33/64/非对齐/batch>1/UPLO='U'（当前只覆盖 n=8 + UPLO='L'）
2. 补 `n≥100` 的用例以验证 **MGS 重正交**在 CPU 域的实际效果（预期：不加重正交则 orth 超 1e-4）
3. 真机（910B）跑一次，确认 `KERNEL_TYPE_AIV_ONLY` 与 DataCopy 路径
