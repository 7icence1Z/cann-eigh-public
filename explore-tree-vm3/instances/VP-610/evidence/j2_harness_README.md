# J2 数值 harness（非提交件，跑在 /tmp）

- 源：`/tmp/vm3-VP-610-sim/{main.cpp, inst_base.cpp, inst_var.cpp, inst_mut.cpp, build.sh}`
- `main.cpp` 用 CPU 域 tikicpulib 直接调用真实 kernel 入口
  `linalg_eigh<float>(A, w, V, workspace, tiling)`，按 `op_host` 同一公式传 workspace（64MB 足够），
  填对称矩阵、跑完后 dump `w` 与 `V` 的原始 float 二进制。
- 两个必要修正（否则拿不到 GM 路径的任何输出）：
  1. n>50 在 `ASCENDC_CPU_DEBUG` 下有 `GetSubBlockNum()<=1 → return` 守卫 ⇒ 必须 `SetKernelMode(MIX_MODE)`
     才会让 AIV 拿到 `subnum=2`；AIC 与 AIV_1 各自提前 return，实际只有 AIV_0 计算。
  2. 在 `SetKernelMode` **之后**给 `g_taskRation` 赋值无效（会被覆盖），不要依赖它。
- 重新编译：`bash /tmp/vm3-VP-610-sim/build.sh`（`-I.../work/W24-V610-rowdma/code/op_kernel`）
- 运行需要 `LD_LIBRARY_PATH=$ASCEND_HOME_PATH/x86_64-linux/lib64` 等（build.sh 的 rpath 不含 libruntime_common）。
- ⚠ 仿真墙钟**不可**作性能判据：sim 的 DataCopyPad 是 memcpy、GM 标量是数组索引，无 MTE/标量队列成本模型
  （本例变体在 sim 里 0.5s→2.1s 反而更慢，真机结论必须来自平台 time）。
