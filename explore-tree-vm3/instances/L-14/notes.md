# L-14 · m=n 时 residuals 不写 —— 笔记

**怎么测的**（三路证据，全部在 tikicpulib CPU 功能仿真上）
1. 代码路径：`grep -n mResGm submit/code/op_kernel/linalg_lstsq.cpp` → 只有 41(Init 绑定)/321(写入)/335(声明)；写点在 `if (mA > mN)`（289）块内。`SetGlobalBuffer`（kernel_tensor_impl.h:1169）是纯字段赋值，不解引用 ⇒ 空指针安全。
2. 官方入口：`bash local/cpu_sim/build_and_run_lstsq.sh --m=64 --n=64 --k=4` → PASS（sol_worst_rel 5.77e-04）；m==n 时 harness 的残差比较段 `if (a.m > a.n)` 不执行。
3. 探针（只改 /tmp 副本的 cpu_sim_main.cpp，见 `evidence/patch_sim.py`）：`--res-sentinel=1` 把 rGM 预填 NaN(0x7fc00000)，跑后按位核对；`--res-null=1` 直接传 nullptr；`--case-raw`/`--sol-out` 用于 numpy 对拍。

**结果**：m=64,n=64 → `checked=12 changed=0 RES_UNTOUCHED`；对照 m=68,n=64 → `changed=4 RES_WRITTEN`；nullptr → exit success + solution PASS；numpy 对拍 `bad=0/256 max_abs_err=3.836e-06`，且 numpy 的 residuals.shape=(0,) 证明 m=n 契约就是空张量。

**坑**
- `res_worst_rel=0.000e+00 / bad_res=0` 在 m==n 时只意味着"没比较"，不能当证据；必须用哨兵/空指针实验。
- 直接跑 `build-probe/app_cpu` 会缺 `libascend_hal.so`，要先 `source $ASCEND_HOME_PATH/set_env.sh`（见 `run_app.sh` 做法）。
- 系统 `/usr/bin/python3` 无 numpy；机器上带 numpy 的是 `/home/wzh/cuda-venv/bin/python`。
- 输出目录要用 `LSTSQ_CPU_SIM_OUT` 隔离，避免多 lane 并发互覆盖。

**复现**
```
S=/tmp/vm3-L-14/lstsq; cp -r /home/wzh/go/cannjudge/lstsq/{submit,local} $S/
bash $S/local/cpu_sim/build_and_run_lstsq.sh --m=64 --n=64 --k=4
python3 /tmp/vm3-L-14/patch_sim.py && LSTSQ_CPU_SIM_OUT=/tmp/vm3-L-14/build-probe bash $S/local/cpu_sim/build_and_run_lstsq.sh --build-only
bash /tmp/vm3-L-14/run_app.sh --m=64 --n=64 --k=4 --res-sentinel=1 --retries=1
bash /tmp/vm3-L-14/run_app.sh --m=68 --n=64 --k=4 --res-sentinel=1 --retries=1
bash /tmp/vm3-L-14/run_app.sh --m=64 --n=64 --k=4 --res-null=1 --retries=1
```
