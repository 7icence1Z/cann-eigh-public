# VP-616 · eigh TransposeGm 4n² 标量转置改行块 DataCopyPad

- **怎么测**：`submit/code/op_kernel/linalg_eigh.cpp:2521` 的 TransposeGm 是 n² 迭代 × (2 GM 读 + 2 GM 写) = 4n² 次 GM 标量（n=200→160000、n=256→262144）；在 `variants/W25-V616-transtile` 改为 CB=8 列块行块 DMA（ZB 行整行 8n B→UB、UB 内标量转置、ZBT 行 64 B 段写回）；`bash work/W24-V609-rscan/build.sh <variant>` 编译，`EXTRA_DEF='-DEIGH_KERNEL_PATH="..."' bash work/dstedc/sim/run.sh <n> 2 U 5` 与基底 dump cmp。
- **坑 1（最大）**：指定基底 `variants/safe128` 里 `TransposeGm` **0 处**（所有 safe*/baseline 变体都是 0），且 L2707 `n>128 → return` ⇒ 假设的 4n² 只存在于 `submit/code`（N200OPT，无 gm-ub-cache）。变体以 submit/code 为父，**未改 submit**（用 `work/dstedc/sim/instantiate.cpp` 的 `EIGH_KERNEL_PATH` 切编译）。
- **坑 2**：`run.sh` 硬编码 `-Isubmit/code/op_kernel`；切变体必须走 `EXTRA_DEF='-DEIGH_KERNEL_PATH="../../../work/..."'`（相对 `work/dstedc/sim/`）。`SKIP_BUILD=1` 复跑要 cd 到 eigh 根且 `OUT` 指向同一 build 目录。
- **坑 3**：`LocalTensor::operator[]` 返回句柄，`ub[a] = ub[b]` **不写元素** —— 首版因此 n=200 的 V 段 40000/40000 全错（w 段全对，精确定位到本函数）；改 `ub.SetValue(a, ub.GetValue(b))` 后 n=200 dump 与基底字节一致（md5 4a811ba8…）。这让 n=200 的 diff 成为有鉴别力的证据。
- **坑 4**：ZBT 列写的 `dstStride=(8n-8)/32` 非整数（n=200→1592 B 不是 32B 倍数）⇒ 列走向量 DMA 不可行，必须「整行读入 UB + UB 内转置 + 按 ZBT 行分段写」。
- **坑 5**：n=64/128 时 ZBT=-1、TransposeGm 不调用 ⇒ 那两 shape 的 diff=0 无鉴别力；n=200（CPU 仿真 43~53 s/次）才是唯一可判 shape；n=256 因 L2860 `n>200 return` 不执行。
- **结论**：变体工程上成立（rc=0、n=200 字节一致、对齐全 PASS），但 n=200 单 case 75 s 下 160000 次 GM 标量按 9.4 µs/次上界仅 1.50 s = **2.0% ≪ 8%** ⇒ 假设被否证（FAIL / dead_end）。
- **复现**：`evidence/j1_transpose_locate.txt`、`j2_diff.patch`、`j2_align_check.txt`、`j2_build.log`、`j3_sim_200_diff.txt`、`j4_time_model.txt`。
