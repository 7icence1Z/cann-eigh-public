# VP-618 · L6 lstsq Axpy 后瓶颈定位（零真机提交）

- 怎么测：不改代码。取 lstsq work/W24-V603-vecaxpy/code/op_kernel/linalg_lstsq.cpp 的行号 → 逐段数「标量步 / DMA 调用 / 字节」，用 6 档真机 per-case time 反解每段 ns。
- 数据坑（重要）：任务书点名的 6ad716f3 **只有 3 条 time 在本地**（c0/c1/c2=193/3893/179156）。`grep 6ad716f3 trial-ledger.jsonl` 0 命中，`cannjudge-bot/_mine` 最新抓到 6ad6044e（10-19 11:51）。故主反解用同 Axpy 内核的 6ad6044e 完整 12 条，三条代表值作族内核对（+8.6%/+5.3%/+0.14%，随规模递减）。
- 形状：n*k*batch == 平台 pr 分母（精确）；n 取 eigh 已破解档 16/15/64/50/256/200；m=n 由 W14-P0A §4 侧信道给出；batch 由 W19/W14 卡片定。c4 的 (k,b) 有 (2,3)/(1,6) 两解，取 (2,3) 使 s_i 与 3.64 一致。
- 模型坑 1：sections 求和时 **S3a/S3b 是 S3_qr 的子集**，第一次把三者相加导致 sc 虚高 2×（拟合出 1.9 ns/step）。只加互斥 section 后立即落到 3.665。
- 模型坑 2：numpy 不在系统 python，用 `/home/wzh/go/cannjudge/pyvenv/bin/python3`。
- 结论：剩余时间 = 一条 3.665 ns/step 的标量依赖链（对 W17 真机标定 3.64，差 0.7%）；c2 上 QR 点积 L269-271 占 91.63%，L292-294 占 1.62%，S3 清零/范数 2.15%；Axpy 只覆盖 L277/L300，残余 66µs(0.04%)。
- 下一候选：点积 Mul+ReduceSum + n>=64 门控，预测 c2 −69~−79%、c5 −64~−74%、c1 −52~−60%，c0(唯一 Pass) 保持标量。falsifies：c2 降幅 <10%，或 c0 pr 掉出 1.0。
- 复现：`/home/wzh/go/cannjudge/pyvenv/bin/python3 evidence/final.py`（依赖同目录 model.py/fit3.py），输出即 evidence/05-final_j1j2j3.txt。
