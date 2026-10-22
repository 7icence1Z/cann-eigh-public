# L-18 notes · DMA 启动开销模型
- 怎么测：`cp -r` 提交源到 `/tmp/vm3-L-18/lstsq`，静态读 `op_kernel/linalg_lstsq.cpp` 的 18 处 DataCopyPad 站点（L112/125/126/139/152/153/166/197/210/220/233/244/256/261/279/300/309/321），按循环边界逐项计数，代入 G3a=(768,384,k=4,batch=1)。
- 精确计数：228,685 次/batch = A转置 73,824 + B转置 864 + QR 150,912 + 回代 1,541 + residuals 1,544（公式 `ceil(m/8)*(1+2n)` / `ceil(m/8)*(1+2k)` / `n(n+1)+2nk` / `k(n+1)+1` / `k(n+2)`）。
- 判据1/2：×1µs = 228.685 ms = 0.2287 s，对 best 316µs = **723.7×**（对 2.8ms = 81.7×）。L-17 的 ~295k 是 work 标度 m·n·batch，不是 DMA 次数（比值 0.775）。
- 判据3：2D DataCopyPad 一次搬 G 列（blockLen=m*4），G=8/16/32/48 → 降 7.6×/14.0×/24.6×/32.8×，1µs 模型 30.3/16.3/9.3/7.0 ms；UB 可用 163,840B ⇒ G_max=53，G=48 仍 6,973 次（需 ≤316 次才达 316µs）。
- 坑1：`cp -r a b $S/` 要求 `$S` 已存在，否则 "target ... No such file or directory"；先 `mkdir -p $S`。
- 坑2：L-17 无 `result.json`，其计数必须自己从源码复算，不能引用空文件。
- 坑3：G3a 的 batch=1（manifest.json L69-73），所以 0.229s 是"百毫秒级"而非"秒级"；只有 batch≥5 才到秒。
- 为什么 INCONCLUSIVE：1µs/次 无本机实测（无 npu-smi、禁提交）；eigh 的 3.64ns/步 标定给 832µs（2.63× best），与 1µs 模型差 275×，两标定结论相反。
- 复现：`mkdir -p /tmp/vm3-L-18/lstsq && cp -r /home/wzh/go/cannjudge/lstsq/{submit,local} /tmp/vm3-L-18/lstsq/ && python3 /home/wzh/go/verimode3/instances/L-18/evidence/dma_count_model.py`
