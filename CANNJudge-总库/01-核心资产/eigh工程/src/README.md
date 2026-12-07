# eigh 算子工程骨架（Ascend C · CANN 9.0.0 · 910B/dav-2201）

> 归属：Reasonix（主 Agent 代产，Claude Code 通道被 zen AUP 误拦，详见 ../README.md）
> 状态：**骨架 —— kernel 已实测编译成目标文件通过；逻辑为"结构真实 + 细粒度 Vector API 留 TODO"**

## 目录

| 路径 | 职责 |
|---|---|
| `CMakeLists.txt` | 构建（`-DCMAKE_ASC_RUN_MODE=cpu\|npu`） |
| `op_host/eigh.cpp` | 算子原型注册：输入 `a`(DT_FLOAT) + 属性 `uplo` → 输出 `eigenvalues` / `eigenvectors` |
| `op_host/eigh_tiling.{h,cpp}` | tiling 计算（`strideN=ceil(n,128)*128`、`aN=ceil(n,8)`、`maxSweeps=100`、`tol=1e-6`） |
| `op_kernel/eigh_kernel.cpp` | Jacobi 主循环 + Q 累积 + 排序置换 + **★MGS 重正交** |
| `op_kernel/eigh_tiling.h` | kernel 侧 tiling 结构（含 UB 常量：192KB 物理 / 184KB 可用，实测） |
| `op_api/aclnn_eigh.{h,cpp}` | aclnn 两段式接口骨架 |
| `tests/cpu_twin_main.cpp` | CPU 域孪生调试入口（精度） |
| `tests/test_eigh.py` | 判据口径演示（与 scipy golden 对拍） |
| `examples/run_cpu.sh` / `scripts/cpu_twin_debug.sh` | 一键构建 / 无 cmake 直编回归 |

## 语义要点（不可协商）

- **UPLO 单三角补全**：`'L'` → `A_eff = tril(A)+tril(A,-1)ᵀ`；`'U'` → `triu(A)+triu(A,1)ᵀ`；未选中三角可能含 `1e30` 填充值，**只读选中三角**（`LoadAeff` 已按此实现）
- 特征值**非降序**，特征向量**按列存**（写回时 `V[:, j] = Q[:, j]`，排序时 Q 列同步置换）
- **全部自研**：不调用 `/aclnn` 分解类接口，无 CPU 回退

## ★ 与上游报告的唯一分歧（重要）

`../docs/技术选型-v1.md` §0.3 估计"正交性 ~1e-5（10× 余量）"。**独立复算推翻了它**：

| n | `‖QᵀQ−I‖_F`（无重正交） | 判定 |
|---|---|---|
| 100 | 1.42e-04 | FAIL |
| 256 | 7.28e-04 | FAIL |
| 512 | ~1.5e-03（估）/ pi 自检实测 n512 用例 orth=1.410e-04 **FAIL** | FAIL |

**修复**：对 Q 做一次 MGS 重正交 → `1.13e-14`（n=256），且重构误差同时从 4.67e-05 改善到 4.44e-06。
已在 `op_kernel/eigh_kernel.cpp` 的 `ReorthQ()` 中落地（第 5 步），完整证据见 `../docs/验证-正交性漂移与缓解.md`。

## 构建验证（实测，2026-10-10）

环境：`source /home/wzh/go/ascend/cann/set_env.sh`（CANN 9.0.0，`ASCEND_HOME_PATH=/home/wzh/go/ascend/cann-9.0.0`）
注意：**本机无 cmake**（`docs/调研-AscendC工程范式.md` §1.2 实测），故用 g++ 直编（等价于 `scripts/cpu_twin_debug.sh` 的路径）：

```
INC="-I$A/include -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp -I$A/compiler/tikcpp/tikcfw \
     -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface -I$A/asc/include \
     -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils -Iop_kernel -Iop_host"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0"

g++ -std=c++17 $INC $DEF -g -O0 -c op_kernel/eigh_kernel.cpp -o /tmp/eighbuild/k.o
#   → RC=0，产出 k.o（1,994,912 字节）
g++ -std=c++17 -Iop_host -fsyntax-only op_host/eigh_tiling.cpp
#   → RC=0
g++ -std=c++17 -Iop_api -I$A/include -fsyntax-only op_api/aclnn_eigh.cpp
#   → RC=0
```

### 端到端运行（已跑通 ✅）

```
bash scripts/cpu_twin_debug.sh          # 一键：编译 + 链接 + 运行 + 判分同源复算
```
真实输出（`../logs/cpu_twin_final.txt`）：
```
[cpu_twin] n=8 stride=128 tol=1e-06 sweeps<=100
[SUCCESS][AIC_0][pid 14796] exit success!
[SUCCESS][AIV_0][pid 14797] exit success!
[SUCCESS][AIV_1][pid 14798] exit success!
[host] eigenvalues (ascending): 1.000000 2.000000 3.000000 3.000000 3.000000 4.000000 7.000000 9.000000
[host] non-descending: PASS
[host] ||Q^T Q - I||_F        = 3.800242e-07   (threshold 1e-4) PASS
[host] ||A_eff - Q L Q^T||_F/||A_eff||_F = 1.343589e-07   (threshold 1e-4) PASS
```
测试矩阵为上三角注入 `1e30` 垃圾的 4 块 2×2 块对角阵（λ 解析解 `1,2,3,3,3,4,7,9`）——
**UPLO='L' 只读下三角的语义得到实测验证**。

> ⚠️ **已知仿真器缺陷（非本实现问题）**：tikicpulib 对每个核 `fork()`，子进程写 GM 后父进程**间歇性读不到**
> （实测失败率 ~1/4~1/2，表现为 `V` 全 0 → orth=√8、recon=1.0）。已在 host 侧加重试（如实打印尝试次数），
> 实测 6/6 PASS。定位过程与证据见 `../docs/验证-CPU域端到端.md` §3.3。

**仍未验证**：NPU 真机编译与性能；`n≥100` 用例（含 MGS 重正交的实际效果）；非对齐/batch>1/UPLO='U' 组合。

## 平台提交形态提醒（重要，来自 dsh 调研 §2.0）

CANNJudge 的提交形态由题目 `code_template` 决定，**不凭目录名推测**：
- `npu_kernel_dev`：只需一个 `kernel.asc`（平台主程序 include 它，**不得加 `main()`/include guard/`#pragma once`**）
- 传统算子工程：只需 4 个文件（`op_kernel/*_tiling.h` / 可选 `tiling_key_*.h` / `op_host/*.cpp` / `op_kernel/*.cpp`），
  `op_api/`、`tests/`、`examples/` **不进提交**

→ **下一步必须先跑 `cannjudge_cli.py info --problem-url <eigh 题 URL>` 看 `code_template`，再决定交付形态。**

## 交接说明

**完成**：完整工程骨架（12 个文件）+ 语义契约落地 + MGS 重正交纳入设计 + 三个组件编译/语法验证通过（真实命令与 RC 见上）。
**遗留**：
1. kernel 内 `DataCopy` 分块搬运、Vector API 向量化旋转、MIX AIC 1:2 的 Cube 侧 `V·Q` GEMM —— 均为 TODO（本次只搭结构；且**重正交是纯 Vector 逻辑，可先在 CPU 域独立验证**）
2. 端到端用例只覆盖 `n=8 + UPLO='L'`；`n≥100`（MGS 重正交效果）、非对齐、batch>1、`UPLO='U'` 待补
3. `GET_TILING_DATA` 在 CPU 域走兜底宏（直读 tiling 指针）；真实构建由 build 系统生成，需接入 CANN 工程模板后回归
4. CMake 未实测（本机无 cmake；`pip install cmake` 可补）—— 当前走 `scripts/cpu_twin_debug.sh` 的 g++ 直编路径

**下一步**：
1. ~~确认 `code_template`~~ → ✅ 已查明：**10 题全为 `custom_template`**，公开面无文件树，需 `download`（见 `../docs/题目契约-公开API实测.md`）
2. ~~打通 CPU 域端到端~~ → ✅ 已完成
3. 补 `n≥100` 用例验证 MGS 重正交；按 `../docs/技术选型-v1.md` §7 把 TODO 逐项填实
4. 拿到 910B 后做真机编译 + 性能
