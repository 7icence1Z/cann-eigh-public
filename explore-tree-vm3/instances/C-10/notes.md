# C-10 notes

- 怎么测：先把 `work/v13-mixguard/code` 复制到 `/tmp/vm3-C-10-lane/variant/code`，用 `evidence/make_variant.py`
  把 `SolveOne`（230 行）整块复制为 `SolveOneAlt`（仅改函数名 + 内部 `PRINTF("P`→`PRINTF("Q`），
  Process 循环改为 `if ((b & 1u) == 0u)` 分派；再用 `evidence/verify_variant.py` 做归一化 sha256 全等核验，
  然后跑 `compliance_check.py` 与 `bash /tmp/vm3-lane/build_and_check.sh $V c10`。
- 坑 1：`diff -u` 会把复制体尾部的 residuals 段与原文对齐，看起来像“插到 `if (mA > mN)` 中间”，
  实际插入点在 `SolveOne` 之后（用 `read_file` 看第 336–338 行确认）。判断位置别看 diff，看行号。
- 坑 2：`verify_variant.py` 第一版用 `s.index(end, i)` 找函数尾，会把 `SolveOneAlt` 一起吞进去
  （461 行 vs 230 行）；正确做法是以 `SolveOneAlt` 的起始处作为 `SolveOne` 的结束。
- 坑 3：沙箱把带 `$(...)` 嵌套替换/内联解释器的命令判为“dynamic shell command”直接拒绝；拆成单条命令即可。
- 关键证据：PLOG 里 b4 的 b=0/2 打 `P1..P9`、b=1/3 打 `Q1..Q9`；b3 的 b=0/2 打 P、b=1 打 Q —— 分派真生效。
- 复现：
  `SRC=/home/wzh/go/cannjudge/lstsq; V=/tmp/vm3-C-10-lane/variant; rm -rf $V; mkdir -p $V; cp -r $SRC/work/v13-mixguard/code $V/code;`
  `/home/wzh/go/cannjudge/pyvenv/bin/python /home/wzh/go/verimode3/instances/C-10/evidence/make_variant.py $V/code/op_kernel/linalg_lstsq.cpp;`
  `cd $SRC && /home/wzh/go/cannjudge/pyvenv/bin/python tools/compliance_check.py $V/code;`
  `bash /tmp/vm3-lane/build_and_check.sh $V c10`
- 结论边界：本地 CPU 仿真不复现 Ascend 编译期“同一函数体二次进入”问题，本地 PASS 只证明
  语义等价/可编译/无回归；假设本身需真机“本变体 vs v13-mixguard”对照才能定论（见 CHANGELOG §3/§4）。
