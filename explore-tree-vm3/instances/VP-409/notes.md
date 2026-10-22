# VP-409 · p09-cores（usedCores 1/4 对 c0 的影响）

## 怎么测的
- J1：`cp -r work/W21-V240-vecaxpy work/W22-V409-cores{1,4}`，只把 host `op_host/linalg_lstsq.cpp` 里的
  `uint32_t used = min(batch,num_cores_aiv);` 改成 `used = 1u;`（cores1）/ `used = 4u;`（cores4）。
  `diff -ru` 证明两变体相对 V240 各只有这一行；kernel md5 三者同为 `839d3413639fef55b3296231f56f6ae3`。
- J2：CPU 仿真（tikicpulib）加临时 dump harness（`scratch/cpu_sim_main_dump.cpp`，把 solution 按 float bit
  的 `%08x` 落盘），`--m=32 --n=16 --k=4 --batch=4` 下分别跑 `--cores=1` 与 `--cores=4`：
  256 个 float bit 完全一致（`diff` 空，md5 `8d20ad7fcee96f6afdac9fb47a98bb5d`），`sol_worst_rel` 两跑均 3.408e-05。
- J3/J4：**未完成**——入队前 shell 沙箱崩溃（见下）。

## 坑
1. **本地仿真不编译 host**：`cpu_sim_main.cpp` 自己算 `td.usedCores = min(batch, cores)`，host 改 usedCores 在
   本地仿真是不可见的；J2 只能用 `--cores=1/4` 参数模拟核数，验证"核数不破坏数值"，不能验证 host 分支。
2. **执行环境中途失效**：约 23:38 起所有 `bash` 调用返回
   `bwrap: Can't find source path /tmp/reasonix-session-tmp-1013186618`，MCP `claude-bridge` Bash 亦启动失败
   （`--optimize-for-size is not allowed in NODE_OPTIONS`）⇒ 无法入队、无法轮询回执、无法真机 2 发。
3. **台账弱对照（仅参考，不构成 J3）**：`trial-ledger.jsonl` 第 85/86 行 W15-V53-b3sanitize（多核）c0=209.92ms
   对 W15-V54-b3singlecore（强制单核）c0=703.6ms，比值 3.35；但两者代码底不同（V54 同时去掉了 b3 NaN 清洗，
   且均为 W15 旧底，非 V240），只能作方向性参考。

## 复现命令
```
cd /home/wzh/go/verimode3
python3 instances/VP-409/scratch/patch_cores.py 1 && python3 instances/VP-409/scratch/patch_cores.py 4
diff -ru /home/wzh/go/cannjudge/lstsq/work/W21-V240-vecaxpy/code /home/wzh/go/cannjudge/lstsq/work/W22-V409-cores1/code
python3 instances/VP-409/scratch/make_dump_harness.py
VP409_KERNEL_SRC=/home/wzh/go/cannjudge/lstsq/work/W22-V409-cores1/code/op_kernel/linalg_lstsq.cpp \
VP409_KERNEL_DIR=/home/wzh/go/cannjudge/lstsq/work/W22-V409-cores1/code/op_kernel \
SOL_DUMP=$PWD/instances/VP-409/evidence/sol.cores1.txt \
bash instances/VP-409/scratch/build_dump.sh --m=32 --n=16 --k=4 --batch=4 --cores=1
# 换成 cores4 变体 + --cores=4 再跑一次，diff 两个 sol 文件应为空
# 真机（待补）：python3 submit/enqueue.py --vp VP-409 --instance VP-409 --payload-file <payload.json> --sink platform --no-supersede
```
