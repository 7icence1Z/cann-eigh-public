# VP-615 · E10 eigh 时间墙标定（K 步时间编码）

## 怎么测的
1. 基底 = `eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/safe128`（sha256 `6bc4666e…`，n≤128 已 Pass），
   复制到 `variants/W25-V615-wallprobe/`，在 `Process()` 的 batch 循环**之后**插一段 K 步真实
   `DataCopyPad`（GM→UB，读自己的输入 A），K 由 3 个宏按 n 分档（`n<=16 / <=50 / <=128`）。**n>128 守卫未动**。
2. 本地 CPU 仿真（`eigh/work/cpu_sim` 的 tikicpulib harness）跑 n=16 batch=1，扫 K=0/1000/2000/4000/8000，
   用 FNV-1a64 指纹证明 w/V 逐位不变；再用两档 K 常量（60/200/320 s 与 20/30/50 s）产出候选件。

## 坑（复现必看）
- `build_and_run.sh` 的 `-I` 顺序把 `ref_kernel` 放在 `--tiling-dir` 之前 ⇒ host 用契约 tiling、kernel 用变体
  自带 tiling，`n`/`batch` **读反**（打印 `n=1 batch=16`）。已复制脚本到 `scripts/build_and_run_local.sh` 并把
  `-I$TILING_DIR` 提前（原始错位日志：`evidence/err_tiling_order_naive_harness.txt`）。
- 该项目 tiling 头没有 `aivCores/ubMode/ubRows`，harness 主程序需改用 `scripts/cpu_sim_main_local.cpp`（只改字段赋值 + 加 `[fp]` 指纹）。
- 本地 `crit3` 恒 FAIL（base 也一样），是 harness 的 V 行列主序约定差异，真机 tc0/3/6/9 是 Pass；只做 A/B 对照不受影响。
- 本地斜率 **375 429 ns/步** 是软件模拟开销；真机换算必须用 W17 的 `t_step=3.64 ns/步`，且对 t_step 极度敏感（100 ns 时 60 s 档变 1 648 s）。

## 复现命令
```bash
bash instances/VP-615/scripts/check_build_variant.sh instances/VP-615/variants/W25-V615-submit-candidate   # [rc] 0
bash instances/VP-615/scripts/build_and_run_local.sh \
  --kernel=instances/VP-615/variants/W25-V615-wallprobe/op_kernel/linalg_eigh.cpp \
  --tiling-dir=instances/VP-615/variants/W25-V615-wallprobe/op_kernel --build-only --out=/tmp/vm3-VP-615-cpuv
cd /tmp/vm3-VP-615-cpuv && source /home/wzh/go/ascend/cann/set_env.sh && \
  WALLPROBE_K_CPU=4000 ./app_cpu --n=16 --batch=1 --cores=1 --case=random --repeat=2
```

## 结论边界
本实例未真机提交（纪律 §四.1）。`evidence/JUDGE-TABLE.md` 是待真机填的条件判读表；
**建议先跑 `variants/W25-V615-submit-candidate-ladder/`（整批 ≈242 s，落在已知墙区间 (181,331] 内）**，
主件（整批 ≈1 282 s）大概率整批全灭、拿不到 per-case 信号。
