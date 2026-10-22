# L-12 备注（SetBlockDim 与核内 step）

- 测法：把 `submit`/`local` 复制到 `/tmp/vm3-L-12/lstsq`，在**沙箱副本**的 kernel 里加 3 行 `AscendC::PRINTF` 探针（`linalg_lstsq.cpp` 的 `Process()` 与 kernel 入口），用 `local/cpu_sim/build_and_run_L12.sh` 跑 tikicpulib 仿真，记录 `(usedCores, GetBlockNum, blockIdx, b)`。
- 判据 1：`grep -rn usedCores submit/code/` → 仅 host `linalg_lstsq.cpp:47` 写 + tiling 头 `:12` 声明；kernel `.cpp` 0 处，`Init()` 也没传该字段 ⇒ tiling 字段未被 kernel 读。
- 判据 2：host `used = min(batch, GetCoreNumAiv())` → `usedCores = used` 且 `SetBlockDim(used)`（同变量恒等）；仿真实测 `L12TILING usedCores=3` == `L12PROBE blocknum=3`（cores=2/1 同样相等）。
- 判据 3：batch=3 在 cores=3/2/1 下 `L12START/L12DONE` 对 b=0,1,2 各恰好 1 次（无重复写），数值 `sol_worst_rel=2.086e-05`、`bad_sol=0`，`python3 simulate_dispatch.py` 复算 `duplicate_batches=[]`；cores=1 时 idx0 串行处理 3 个 batch，也无重复。
- 坑：`ccec -E` 不能带 `-o`（报 "generating multiple output files"）；直接跑 `app_cpu` 会缺 `libruntime_common.so`，须先 `source cann/set_env.sh`（见 `/tmp/vm3-L-12/run_one.sh`）。
- 旁证（另立假设）：MIX 仿真 `--batch=6 --cores=3 --mode=mix` 时 `blocknum=3` 但 AIV 有 6 个，`idx0`/`idx3` 都处理 `b=3`（b=4/5 同理）⇒ `batch>blockDim` 时重复写；且 `ccec -E` 显示本 include 组合下 `KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY)` 展开为空语句，真机是否 MIX 需按真机构建 include 组合复核。
- 复现：`cp -r /home/wzh/go/cannjudge/lstsq/{submit,local} /tmp/vm3-L-12/lstsq/`；探针 diff 见 `evidence/02-host-setblockdim.txt`（原始文件为沙箱内 `linalg_lstsq.cpp.orig`）；运行 `L12_OUT=/tmp/vm3-L-12/build-aiv2 bash /tmp/vm3-L-12/lstsq/local/cpu_sim/build_and_run_L12.sh --m=32 --n=16 --k=4 --batch=3 --cores=3 --mode=aiv`。
