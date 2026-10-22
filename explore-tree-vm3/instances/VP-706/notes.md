# VP-706 · 门禁窗标定：nk-1 加绝对 1e-6

基线 `W32-V712-nonzero-clear/code` → 变体 `W34-VP-706-gate-window-1e6/code`，只在 `op_kernel/linalg_lstsq.cpp:409`（`(void)b;` 之后、`DataCopyPad` 写 GM 之前）插一行
`ubSol.SetValue(mN * mK - 1u, ubSol.GetValue(mN * mK - 1u) + 1e-6f);`，diff 单文件单 hunk +1 行。

复现：
```bash
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-706-gate-window-1e6/code VP-706 --m=64 --n=16 --k=1 --batch=1 --cores=1
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-706-gate-window-1e6/code VP-706 --m=64 --n=64 --k=8 --batch=1 --cores=1
python3 /home/wzh/go/cannjudge/lstsq/tools/compliance_check.py /home/wzh/go/cannjudge/lstsq/work/W34-VP-706-gate-window-1e6/code
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W34-VP-706-gate-window-1e6/code VP-706 --build-only
```

坑：64x64x8 的 nk-1 值 62.73，f32 ULP=3.81e-6，+1e-6 被舍入完全吸收（bits 0x427aec5b 与基线一致）⇒ 该 shape PASS 不证明 1e-6 安全。真正生效的是 64x16x1（值 28.616，ULP=1.91e-6，1e-6≈0.52 ULP → 向上进位 1 ULP）。
生效性/窗标定用 /tmp 探针（`/tmp/vm3-VP-706-probe` 多打印一行 nk-1 的 f32 bits+golden；`/tmp/vm3-VP-706-window-scan` 扫 4e-6~4e-3），未改动工作变体与项目树。
结论：门禁为 ATOL 1e-4 + RTOL 1e-4·|v|（|v|=28.616 阈值 2.96e-3，|v|=62.73 为 6.37e-3），1e-6 远在窗内 ⇒ 非"逐位相等"，不必复刻 golden。
