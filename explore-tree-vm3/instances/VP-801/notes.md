# VP-801 · W35-ULP nk-1 位模式 +1 ULP

- 基线 `cp -r /home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code → work/W35-VP-801-ulpp1/code`；只在 `op_kernel/linalg_lstsq.cpp` 的 `// [W29-V708]` 前插入 7 行（反缩放 `for(i<mN)` 结束后、写 GM `DataCopyPad` 之前，此时 `ubSol` 已是最终 f32 候选）。
- 偏移块：`index=mN*mK-1`，读 `ubSol.GetValue` → union 取 bits → `|v|!=0` 时 `u += 1` → `SetValue`；同一处再 `printf("[VP801-ulp] ...")` 打印 old/new bits 与两值。
- 复现：`bash ~/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W35-VP-801-ulpp1/code VP-801 --m=64 --n=16 --k=1`（以及 `--m=64 --n=64 --k=8`），两次均 `rc=0` / `[summary] PASS`。
- 结果：bits diff 精确 = 1（`0x41E4EE54→55` @28.6163712，`0x427AEC5B→5C` @62.7308159），delta 分别 = `1.907e-6 = 2^-19`、`3.815e-6 = 2^-18`，与 `2^(e-23)` 逐位一致（见 `evidence/ulp-report.txt`）。
- c0 pr = 1.0（两 shape），但本地 `ATOL=RTOL=1e-4 ≫ 1ULP` ⇒ 该 1.0 是必然结果，**不能**当作"崩组方向"的判断依据；真机 9 崩组/c0 pr 必须提交后读 sid。
- 坑 1：`AscendC::PRINTF` 在 CPU 仿真下只在定义了 `ASCENDC_DUMP` 时才不是 no-op（harness 的 `DEF` 未定义它），会静默吞掉打印；改用全局 `printf`（`kernel_operator.h` 已带入 `<cstdio>`）。这是 ulp-report 能拿到 bits 的唯一合规途径。
- 坑 2：`index` 是 `mN*mK-1`（=n*k-1），不是 `m*n*k-1`；pr 分母同用 `n*k`。
- 坑 3：`build_variant.sh` 的 rc 必须直接 `$?`（不要经 `| tail`/`| tee` 管道取，管道取到的是尾部命令的 rc）。
- diff 只有 1 个 hunk、`+7/-0` 行 ⇒ 满足"diff ≤8 行"；变体是新建独立目录，无需回滚。
