# W24-VP605 · nk-1 值编码 time 侧信道探针（L5）

**结论**：2-bit 线性 time 编码探针设计闭合——P1 读 `solution[nk-1]` 的 mantissa 高两位（bit22/bit21），
P2 读 exp 桶 127/128/129；`iters = code * 40000`（×4 标定，档间 145.6µs，SNR 18.0× 于 8.07µs 波动）。
本地 m=128/n=64/k=4/batch=1 三变体编译 rc=0、数值 PASS，dump 对拍 sol/res/ws 全 bit 级相同（探针零副作用）。
最长档 `t_max = 208.36 + 120000×3.64ns = 645.16µs`，远低于台账已正常判分的 717.42µs / 1295141.68µs。

**代码**：`work/W24-V605-sideband/{base,P1-mantissa2,P2-expbucket}`（base = W17-V79 J5 骨架原封，md5 cdd629f6）。
P1/P2 只改第 6 段（33/34 行 diff），循环仍写已用完的 AT 区，不触碰 solution/residuals。

**坑**：① 任务书"尾数 bit23-22"的 bit23 实为 exp LSB，按位号取 mantissa 最高两位 bit22/bit21，约定写在源码注释；
② `build_variant.sh` 前台调用会在 120s 被工具截断但进程存活（iters=120000 的 P2 仿真需 ~131s），须用后台 job 等；
③ iters→µs 斜率只有 W17-VP208 标定值（3.64ns/步），真机未实测，偏 ±2× 须按 `(t3−t0)/120000` 重标。

**产物**：`verimode3/instances/VP-605/{result.json,notes.md,evidence/}`（判读表 `evidence/reading.md`、时间核算 `evidence/time_budget.md`）。
本实例零平台提交；真机一次发由 `submit/worker.py` 串行完成。
