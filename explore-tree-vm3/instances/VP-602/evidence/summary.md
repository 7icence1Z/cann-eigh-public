# VP-602 证据汇总（W33 · C1 关闭 mA∈[64,256) 向量门控）

基线：`work/W32-V712-nonzero-clear/code`；变体：`/tmp/vm3-VP-602-code`（单行 `if (mA >= 64u && mA < 256u)` → `if (false)`）。
harness：`lstsq/local/cpu_sim/build_and_run_lstsq.sh`（tikicpulib 功能仿真，`LSTSQ_KERNEL_SRC` 指定源码，构建产物落 `/tmp/vm3-VP-602-build-{base,var}`）。

## 数值 + wall_ms（每行一条 `[result]`，日志见同名 .log）

| tag | shape | 分支归属 | sol_worst_rel | bad_sol | bad_res | wall_ms | 判定 |
|---|---|---|---|---|---|---|---|
| base_shape1_m64n64k8      | m=64  n=64 k=8 | 向量门控内 | 2.978e-04 | 0 | 0 | 12940.2 | PASS |
| base_shape1_rep2         | m=64  n=64 k=8 | 向量门控内 | 2.978e-04 | 0 | 0 | 13018.1 | PASS |
| var_shape1_m64n64k8      | m=64  n=64 k=8 | 标量(关门控) | 9.804e-05 | 0 | 0 | 7520.7  | PASS |
| var_shape1_rep2          | m=64  n=64 k=8 | 标量(关门控) | 9.804e-05 | 0 | 0 | 7634.9  | PASS |
| base_shape2_m256n64k8    | m=256 n=64 k=8 | 标量(m>=256) | 1.041e-04 | 0 | 0 | 10381.6 | PASS |
| var_shape2_m256n64k8     | m=256 n=64 k=8 | 标量(m>=256) | 1.041e-04 | 0 | 0 | 10254.2 | PASS |
| base_m128n64k8           | m=128 n=64 k=8 | 向量门控内 | 5.094e-05 | 0 | 0 | 14407.9 | PASS |
| var_m128n64k8            | m=128 n=64 k=8 | 标量(关门控) | 9.542e-05 | 0 | 0 | 8598.8  | PASS |
| base_m32n32k8            | m=32  n=32 k=8 | 标量(m<64)  | 1.254e-04 | 0 | 0 | 2279.6  | PASS |
| var_m32n32k8             | m=32  n=32 k=8 | 标量(m<64)  | 1.254e-04 | 0 | 0 | 2275.5  | PASS |

## 关键结论

1. **作用域锁定**：m=32 与 m=256 两组基线/变体 `sol_worst_rel` **逐位相同**（1.254e-04 / 1.041e-04），wall_ms 差 <2%（噪声）⇒ 改动未触及 m<64、m>=256 路径；m=64 / m=128 数值改变 ⇒ 门控确被绕开，作用域恰为 64<=mA<256。
2. **judge-1（两 shape PASS）**：变体 m=64、m=256 均 `[summary] PASS`、`bad_sol=0 && bad_res=0` ⇒ **满足**。
3. **judge-2（wall_ms 上升 +30%~80%，bad_sol=0）**：shape1 均值 12979.2 → 7577.8 ms = **-41.62%**（单次 -41.88% / -41.35%），m=128 亦 -40.32%；方向相反 ⇒ **不满足**（bad_sol=0 部分成立）。
4. **judge-3（diff 单行）**：`diff_close_vecgate.patch` 仅 1 行 -/+，`diff -rq` 全树仅 `op_kernel/linalg_lstsq.cpp` 不同，else 标量分支原样保留 ⇒ **满足**。
5. wall_ms 与真机性能反向（VP-603 教训复现：向量化分支在 tikicpulib 内反而慢 71.3% = 12979.2/7577.8），本地不能作为性能判据；真机 pr（崩因）本地仿真无法覆盖。

复现：
```
BASE=/home/wzh/go/cannjudge/lstsq/work/W32-V712-nonzero-clear/code/op_kernel/linalg_lstsq.cpp
VAR=/tmp/vm3-VP-602-code/op_kernel/linalg_lstsq.cpp
VM3_VP=VP-602 LSTSQ_CPU_SIM_OUT=/tmp/vm3-VP-602-build-var LSTSQ_KERNEL_SRC=$VAR \
  bash /home/wzh/go/cannjudge/lstsq/local/cpu_sim/build_and_run_lstsq.sh --m=64 --n=64 --k=8 --batch=1 --cores=1
```
