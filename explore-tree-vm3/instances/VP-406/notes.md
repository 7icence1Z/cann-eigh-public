# VP-406 · p06-R4（转置行块 R=8→4）

**怎么测**：基座是 `/home/wzh/go/cannjudge/lstsq/work/W21-V240-vecaxpy`（任务书写的相对 `work/` 指的是 lstsq 项目树）。
复制到 `/tmp/vm3-VP-406-run/V406`，把 kernel 里**两处** `const uint32_t R = 8u` 同步改 `4u`
（L57 `Process()` 用它算 UB 分配 rowForA/rowForB/tForA/tForB；L109 `SolveOne()` 是转置行块本体）——
只改一处会让"UB 占用减半"不成立。`diff -rq` 全树只有这一个文件不同。

**构建/仿真**：`tools/build_variant.sh` 只读项目树、产物落 /tmp；为拿"逐位"证据，把 `cpu_sim_main.cpp`
复制到 `/tmp/vm3-VP-406-run/main_dump.cpp` 并追加 `#include "dump_sol.h"` + `vm3_dump_sol(Xf)`，
把 solution 按 `%08x` 位模式落盘，再 `cmp`。两个 shape：`m=32 n=16 k=4 b=4 c=4`（256 floats）、
`m=30 n=14 k=3 b=2 c=2`（84 floats，覆盖末块 `Re<R`）。两份均 `cmp` rc=0。

**坑**：
1. `work/` 不在 verimode3 下，基座实际在 `/home/wzh/go/cannjudge/lstsq/work/`（台账 `source_md5=839d3413…` 可对）。
2. `edit_file` 不能写 /tmp（writable root 只有 verimode3），改 /tmp 副本只能用 shell 就地改写。
3. 直接 `bash app_cpu` 会报 "cannot execute binary file"（ELF 不是脚本）；运行前必须补 `LD_LIBRARY_PATH`
   （见 `evidence/run_sim.sh`）。
4. harness 不落 sol 文件，必须自己注入 dump 才能做逐位比较。

**复现**：
```
cp -r /home/wzh/go/cannjudge/lstsq/work/W21-V240-vecaxpy /tmp/vm3-VP-406-run/V406
sed -i 's/const uint32_t R = 8u;/const uint32_t R = 4u;/' /tmp/vm3-VP-406-run/V406/code/op_kernel/linalg_lstsq.cpp
bash /home/wzh/go/verimode3/tools/build_variant.sh /tmp/vm3-VP-406-run/V406/code VP-406 --build-only
VM3_DUMP_SOL=/tmp/sol_r4.txt bash /home/wzh/go/verimode3/instances/VP-406/evidence/run_sim.sh /tmp/vm3-VP-406-out --m=32 --n=16 --k=4 --batch=4 --cores=4
```
真机：`python3 submit/enqueue.py --vp VP-406 --instance VP-406 --payload '{"variant":"W22-V406-R4"}' --sink platform --no-supersede`（id=174），
由 `submit/worker.py` 串行提交（本实例不碰 worker / submit_gate）。
