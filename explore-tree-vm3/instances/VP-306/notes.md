# VP-306 笔记（n06-colscale-probe）

- 底：`/home/wzh/go/cannjudge/lstsq/work/W17-V76-colscale/code`（md5 18f5487c…），复制到 `work/W19-V306-colscale-cbits/code`。
- 只加一块 CBITS 只读打印（QR 循环结束后、`P4 QR ok` 后、回代前）：取 `mWs[btBase+(mK-1)*mMp]`，读第 `mN-1` 元素，打印 `b/bits/val`；只读 `ubC`，不写任何输出。
- 构建/运行：`bash tools/build_variant.sh <code> VP-306 --build-only`；再去掉 `--build-only` 加 `--m=32 --n=16 --k=4 --batch=4 --cores=4`（其它形状换 `--m/--n`，c6 加 `--seed=20261018`）。
- 坑 1：`build_variant.sh` 每次重新编译，c8(768,384) 的 CPU-sim 是 O(m·n²)，按 c1 实测 10.9s 外推 40+ 分钟，20 分钟预算内跑不完（已 kill）——c8 用同算术序 f32 复刻（evidence/c8rep.cpp），复刻在 c0/c1/c6 上与探针 bit-identical。
- 坑 2：J3 逐位等价不能只比 `sol_worst_rel`：把 `cpu_sim_main.cpp` 复制到 /tmp，加 `VM3_SOL_DUMP` 环境变量写 solution 原始字节，两版 sha256/cmp 才可机器判定（patch 见 evidence/harness_dump.patch）。
- 坑 3：V70 的 C bits 直接读并行实例 `instances/VP-301/evidence/sim_*.log`（只读，不写）；VP-301 的 result.json 当时尚未生成，但日志是原始输出。
- 复现命令：`bash tools/build_variant.sh .../W19-V306-colscale-cbits/code VP-306 --m=32 --n=16 --k=4 --batch=4 --cores=4 | grep -E "CBITS|\[result\]"`；复刻：`g++ -O2 -ffp-contract=off -fno-fast-math -o c8rep c8rep.cpp && ./c8rep --m=768 --n=384 --k=4 --batch=4`。
- 结论：CBITS 在列均衡后变化 -2/+4/+4/+16 ulp（量级不变），C 对 f64 误差 ~1.4x 改善；列均衡有效但收益在解端，毒值与列尺度弱相关。
