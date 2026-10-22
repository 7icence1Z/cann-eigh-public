# L-20 · 四边界组合仿真（n=1 / k=1 / m=n / batch=3）

**结论：FAIL（假设被证伪）** —— 3/4 PASS，`n=1` FAIL 且伴随真实 DMA 越界报错。
怎么测：`cp -r .../lstsq/{submit,local} /tmp/vm3-L-20/lstsq/` 后由 `run_cases.sh` 逐 case 调 harness，完整输出 + 真实 exit_code 落 `evidence/case-<label>.log`（本轮回放 2026-10-18 11:45，kernel 与源树 diff=SAME）。
结果：`n=1` exit=1，attempt=1..4 全 FAIL 且数值逐位相同（确定性），每次触发 `ReportTensorSizeOverflow`（需 128 B / 实有 64 B）+ `SIGABRT`；`k=1`、`m=n=64`、`batch=3` 均 exit=0、attempt=1 即 PASS、越界标记 0。
首个失败元素：`solution` batch=0 offset=0，got=0 vs want=-0.66474409，limit=1.6647e-4（residual 同为全 0）。
根因（backtrace 到行）：`linalg_lstsq.cpp:58` 的 `tRow` 按 n 分配 `((8n+7)&~7)*4+32`=64 B（n=1），而 `:139` 复用 `ubRow` 做 B 转置需 `Re*k*4`=128 B（k=4）⇒ 条件 `k > n+1`。
坑 1：harness 默认 `retries=4` 且任一次成功即 exit 0 ⇒ 必须逐条看 `[result] attempt=N`，只看 `[summary] PASS` 会误判。
坑 2：harness 未链 ASAN（g++ 无 `-fsanitize=address`），"无 ASAN 报错"恒真、不算证据；越界用 tikicpulib 运行时校验 + SIGABRT 判定。
坑 3：任务书的 `| tail -5` 会吞掉退出码 ⇒ driver 用「跑完立刻 `RC=$?`」再写日志；本机沙箱拦截 `cd ... && time ... | tail` 之类复合命令，须写成固定 `.sh` 再 `bash file`。
复现：`bash /tmp/vm3-L-20/run_cases.sh n1 --m=64 --n=1 --k=4`（其余 case 换 label/args），汇总 `python3 evidence/summarize.py`，自检 `python3 evidence/verify.py`。
