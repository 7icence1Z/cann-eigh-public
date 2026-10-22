# VP-301 notes（C[n-1][k-1] 位模式探针）

1. **怎么测的**：`cp -a work/W16-V70-normV/code → work/W19-V301-cbits/code`，只在 `op_kernel/linalg_lstsq.cpp` 的 `P4 QR ok` 之后、回代之前插入只读探针：`b+1==mBatch` 时 `DataCopyPad` 把 BT 第 k-1 列（C 列）整列搬进 `ubC`，取列内偏移 `n-1`，用 union 取位模式后 `PRINTF("CBITS b=%d bits=%d val=%f")`。不写 `mWs`/`mSolGm`/`mResGm`。
2. **构建/跑**：`bash tools/build_variant.sh <code> VP-301 --build-only`（rc=0）→ `... --m=32 --n=16 --k=4 --batch=4 --cores=4`（4 核 0.44s）。c6 加 `--seed=20261018`，c1 192×96（10.4s），c8 768×384（282.8s）。
3. **J3 数值等价**：`/tmp/vm3-VP-301-cbits/` 下用 VP-206 的 dump driver（`main_dump.cpp`，只加 `--dump=`，不动数值路径）分别编译 V70 base 与 V301 var，同参数跑，`cmp` 判 `sol.f32`/`res.f32`/`ws.f32` —— c0/c6/c1/c8 全部 `BITIDENTICAL`（含 c8 768×384，base 239s / var 283s）。
4. **读到什么**：c0 `0x3f4458e2`=0.766981、c6 `0x3f5a17e1`=0.851927、c1 `0xbf0917b1`=-0.535518、c8 `0xbe912bf6`=-0.283539，四个都是 normal 指数、|v|∈[0.2,1.0]，且 c0/c6/c1 与 VP-209 本地复刻**逐位一致**。
5. **坑 1**：`BT` 是列主序，目标分量写作 `C[n-1][k-1]`，但物理位置是 `mWs[btBase + (k-1)*mMp + (n-1)]`：先搬整列再取 `GetValue(n-1)`，不要按行主序去算偏移。
6. **坑 2**：`cpCol` 在 QR 循环里是块作用域变量，探针处要自己新建 `DataCopyExtParams cpCb(1, colBytes, 0, 0, 0)`，否则编译不过。
7. **坑 3**：PRINTF 打 `int32_t`，高位为 1 时输出负十进制（如 -1089923151 = `0xbf0917b1`）；比较 bits 前先 `& 0xFFFFFFFF`。
8. **坑 4**：c8 直接跑 CPU 仿真约 239–283s（可接受）；VP-209 当初估 550s 才改用 `gen_inputs` 复刻。本次 c8 用 harness 连续 RNG（seed=20261017），输入与 VP-209 的逐批种子不同，故 bits 不逐位相等（量级一致）。
9. **复现**：见 `evidence/reading.md`、`evidence/cbits_compare.py`、`evidence/diff.txt`；构建/运行日志 `evidence/build.log`、`sim_b4.log`、`sim_c6.log`、`sim_c1.log`、`sim_c8.log`。
