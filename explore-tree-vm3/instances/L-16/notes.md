# L-16 秩亏与零列 NaN

- **方法**：cp 到 `/tmp/vm3-L-16/lstsq-{orig,fixed}`；harness 加 `--zerocol=<j>`（f32 量化前置零列）、`nf_sol/nf_res` 计数、golden 对 R 对角 0 取 x_j=0；编译 `LSTSQ_CPU_SIM_OUT=/tmp/vm3-L-16/build-{orig,fixed} bash local/cpu_sim/build_and_run_lstsq.sh --build-only`；运行前必须 `source /home/wzh/go/ascend/cann/set_env.sh`（否则 libruntime_common.so 缺失）。diff 见 `evidence/{kernel-fix,harness-zerocol}.diff`。
- **判据1 成立**：orig `--m=16 --n=8 --k=1 --zerocol=3` ⇒ `sol_nan_inf=4/8 res_nan_inf=1/1`、sol=`-nan -nan -nan inf`；`--m=32 --n=16 --k=4 --zerocol=0` ⇒ `4/64 4/4`、`-inf inf -inf inf`。根因是回代 `x_j=ubX[j]/R[j][j]=x/0`（linalg_lstsq.cpp:264），`beta=inf` 因 `if(vtv>0)` 并不发生。
- **判据2 成立**：linalg_lstsq.cpp:187/244/267 三处（zeroCol 显式跳过 Householder、R 对角置 0、回代 `djj==0 → x_j=0`）；fixed 零列两例 `nf=0` 且 PASS（margin 0.003 / 0.016）。
- **判据3 不成立**：`bash /tmp/vm3-L-16/batch12.sh` ⇒ **9 PASS / 3 FAIL**（G3a、G3b、B_n1），汇总 `evidence/cases12-summary.json`。
- **归因（FAIL 非修法引入）**：pristine/orig/fixed 三棵树 G3b 逐位相同（`margin=9920.606 bad_sol=1024`），G3a 同；B_n1 为 `DataCopyPad` 128B>64B 越界；orig 与 fixed 的 `[result]` 去 wall_ms 后 **12/12 逐位一致**（`python3 evidence/compare12.py`）⇒ v6 在 n≥256 的 solution 写回失效是既有缺陷。
- **结论**：零列→NaN 假设与修法均成立；但判据 3 字面要求 12 档全 PASS，实测不满足 ⇒ `verdict=FAIL`。
- **坑**：`cp -r a b dst/`（多源 + dst 不存在）先 `mkdir`；`time (...)`/`for`/heredoc 等动态 shell 被 host 拦；harness 的 grep 管道吃掉非零退出码（另记 rc.txt）。
- **纪律**：未提交平台、未改 cannjudge 源树与其它实例目录；写操作限于 `/tmp/vm3-L-16*` 与 `instances/L-16/`。
