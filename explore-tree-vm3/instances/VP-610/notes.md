# VP-610 notes（W24 · E5 行块 DMA 在 safe128 基底复核）

1. 基底不是 `submit/code`（那是 N200OPT），而是 `work/m4-compute-apply-20261016/cannlab-kit/variants/safe128`（无 gm-ub-cache，guard `n>128→return`）。
2. 变体 `work/W24-V610-rowdma/code`：给 `M1DBacktransformGm` 加 out 向量 UB 行缓冲 + 每 k 一次 `DataCopyPad(blockCount=1, blockLen=8nB)` 搬 VB 行，内层 6 次 GM 标量/元素降为 0；54 行 diff。
3. 编译：`bash work/W24-V610-rowdma/check_build.sh /tmp/vm3-VP-610-build` → kernel/host 均 rc=0。
4. 数值：CPU 域 tikicpulib 自建 harness（/tmp/vm3-VP-610-sim），dump w+V 原始 float 后 `cmp`；n=52/64/100 与 64b2(uplo=U) 全部 diff=0；另做"行块缓冲读→0"变异对照证明对比有鉴别力。
5. 坑1：CPU 仿真下 n>50 有 `GetSubBlockNum()<=1 → return` 守卫，必须 `SetKernelMode(MIX_MODE)` 才能让 AIV 拿到 subnum=2（AIC/AIV_1 自行提前 return）；直接赋 `g_taskRation=2` 无效。
6. 坑2：仿真墙钟不能当性能（变体在 sim 里 0.5s→2.1s 更慢，因 sim 的 DataCopyPad 是 memcpy、无 MTE 成本模型）。
7. 结论：假设证伪（上限≈4.3% ≪ 10%）——safe128 上 n=200/256 被守护直接 return（95µs）无可比 time，唯一真算的 n=64 里 backtransform 只占≈5%。
8. 复现：`bash /tmp/vm3-VP-610-sim/build.sh` → `LD_LIBRARY_PATH=$ASCEND_HOME_PATH/x86_64-linux/lib64 … app_base b.bin 64 1 0 1 101`（var 同理）→ `cmp b.bin v.bin`。
