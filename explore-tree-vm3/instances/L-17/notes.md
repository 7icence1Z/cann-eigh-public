# L-17 notes · GM 访问次数与 tmax 预测

- 测法：逐行读 `submit/code/op_kernel/linalg_lstsq.cpp`（v6，348 行），按真实循环结构写计数器 `evidence/count_gm.py`（逐次模拟）与闭式 `evidence/derive.py`，两者对 10 组 (m,n,k) 全部 match。
- 结果：`T = rb*(1+2n) + rb*(1+2k) + [2n+n(n-1)+2nk] + k(n+1) + 1 + [m>n]*k(n+2)`，`rb=ceil(m/8)`。G3a(768,384,k=4) ⇒ 228,685 次；100ns/次 ⇒ 22.8685ms，为 2.8ms 的 8.17×、316µs 的 72.4×。
- 静态核对：18 个 `DataCopyPad(` 调用点（另 2 行注释 + 1 处 `DataCopyPadExtParams` 会让 `grep -c` 显示 21，别直接当调用数）。
- 坑 1：QR 的 `vtv>0` 分支按列满秩取一般情形；这是次数上界，若某步 vtv=0 只会更少，不影响 >2.8ms 的结论。
- 坑 2：G3a 的 k 平台未公布，主结果取 k=4（同 L-04 档位）；k=1..64 敏感性 22.35~33.25ms，全部超 2.8ms。
- 坑 3：100ns/次 是题面代价模型（串行计价），不是真机 DMA 吞吐；真机流水/多核可低于该下界，故结论限定为"该模型下 2.8ms 不可达"。
- 复现：`S=/tmp/vm3-L-17/lstsq; cp -r /home/wzh/go/cannjudge/lstsq/{submit,local} $S/` → `python3 instances/L-17/evidence/count_gm.py --src $S/submit/code/op_kernel/linalg_lstsq.cpp --json instances/L-17/evidence/gm_count.json` → `python3 instances/L-17/evidence/derive.py`。
- 未提交平台、未改其它实例目录；全程只写 `instances/L-17/` 与 `/tmp/vm3-L-17/`。
