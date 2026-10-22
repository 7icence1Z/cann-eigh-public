# L-05 · transpose 的 Rt 与 ubT 索引 — 笔记

**结论**：假设被证伪（verdict=FAIL）。`ubT` 写入与 `DataCopyPad` 源共用同一 stride `Rt=alignUp8(Re)`，`Re=1..8` 时 `Rt` 恒为 8；上界 127 < 128 floats 容量，GM 侧 m=33 上界 632 < 640，均不越界。

怎么测的：
1. 静态建模：`evidence/analyze_ubt.py`（依据 kernel L55/L59/L115-118/L125）枚举 `Re=1..8` 的 `Rt`、`ubT` 读写最大索引、`InitBuffer` 两个容量口径（排布区 128 floats / 含 32B 尾巴 136 floats）、源起点 32B 对齐、GM 列主序逐块上界（m=32/33）。
2. 仿真：`/tmp/vm3-L-05/lstsq` 副本跑 `build_and_run_lstsq.sh --m=33` 与 `--m=32`，两边都 PASS，`sol_worst_rel` 5.223e-06 vs 3.298e-06（1.58x，同量级）。
3. 反证：`/tmp/vm3-L-05-mut` 副本把 L125/126/152/153 改成 `ubT[c*Re]`（模拟 stride 错位）⇒ m=33 直接 `CheckTensorAlignment` 失败（start address 548 非 32B）且 `bad_sol=64`；同变异 m=32 仍 PASS（Re=8 时等价）⇒ harness 对该错位敏感，原版 PASS 是真信号。

坑：
- `tT` 的 `InitBuffer` 多给 32B 尾巴，判越界必须两个口径都算（本点两种口径都不越界）。
- mutation 必须复制到 `/tmp` 再改，源树 `submit/` 只有 `submit/worker.py` 能写。
- `cp -r src1 src2 $S/` 前必须 `mkdir -p $S`，否则整条命令失败。
- harness 只输出相对误差（`sol_worst_rel`/`margin`），不落 solution 数组；跨 m 比较只能用同一相对口径。

复现：
```
S=/tmp/vm3-L-05/lstsq; mkdir -p $S; cp -r /home/wzh/go/cannjudge/lstsq/{submit,local} $S/
VM3_VP=L-05 LSTSQ_CPU_SIM_OUT=/tmp/vm3-L-05/build bash $S/local/cpu_sim/build_and_run_lstsq.sh --m=33 --n=16 --k=4
VM3_VP=L-05 LSTSQ_CPU_SIM_OUT=/tmp/vm3-L-05/build bash $S/local/cpu_sim/build_and_run_lstsq.sh --m=32 --n=16 --k=4
cd /home/wzh/go/verimode3/instances/L-05/evidence && python3 analyze_ubt.py 16 4 32 33
```
