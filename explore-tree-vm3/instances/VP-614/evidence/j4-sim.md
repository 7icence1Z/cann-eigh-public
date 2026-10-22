# J4 — 本地数值 n=200 b=1 seed=5：pr_V = 1.000000

## 复现命令（两条，均在 `/home/wzh/go/cannjudge/eigh` 下）

```bash
# ① 编译并运行 CPU 仿真（EXTRA_DEF 把 instantiate.cpp 的 include 指向本变体 kernel）
mkdir -p /tmp/vm3-VP-614-sim
EXTRA_DEF='-DEIGH_KERNEL_PATH="/home/wzh/go/cannjudge/eigh/work/m4-compute-apply-20261016/cannlab-kit/variants/W25-V614-n200tile/op_kernel/linalg_eigh.cpp"' \
OUT=/tmp/vm3-VP-614-sim bash work/dstedc/sim/run.sh 200 1 0 5 /tmp/vm3-VP-614-sim/out200-seed5.txt

# ② 对拍 numpy.linalg.eigh（rtol=atol=5e-3，阈值 err_ratio<=1e-4）
PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/vm3-VP-614-sim/out200-seed5.txt
```

> 参数说明：`run.sh [n] [batch] [uplo] [seed] [outfile]`，`uplo` 经 `std::atoi` 解析，
> 故任务书写的 `U` 与 `0` 等价（仿真端 `uplo==0 ⇒ i>=j` 取下三角）。
> **不加 `EXTRA_DEF` 时 run.sh 编译的是 `submit/code`（= N200OPT 底，kernel md5 936c99bc）**；
> 本判据要测变体，必须带 `EXTRA_DEF`。日志可证实际编译的正是变体文件：
> ```
> run-seed5.log:6   from .../variants/W25-V614-n200tile/op_kernel/linalg_eigh.cpp:8,
> run-seed5.log:360 .../variants/W25-V614-n200tile/op_kernel/linalg_eigh.cpp:2430:28: required from here
>                       ↑ 2430 正是变体新增的块搬 DataCopyPad 行
> ```

## 结果

| seed | 命令 | 结果 | 判定 |
|---|---|---|---|
| **5** | `run.sh 200 1 0 5` | `pr_V=1.000000 mism=0/40000 err_ratio=0.000e+00 pr_w=1.000000 反号列=0/200 λ_relmax=6.068e-08` | **PASS** |
| 1（附带） | `run.sh 200 1 0 1` | `pr_V=0.995075 mism=197/40000 err_ratio=4.925e-03 反号列=1/200 λ_relmax=1.359e-07` | FAIL（与 N200OPT/VP-608 **逐位相同**） |

- seed=5 的 `pr_V=1.0 / mism=0/40000 / λ_relmax=6.068e-08` 与 VP-608 记录**完全一致**（VP-608 `evidence/j3-sim-n200-seed5.txt`）。
- seed=1 的 `0.995075 / 197 mismatch / 1 列反号` 与 N200OPT 基线**逐位相同** ⇒ 块搬没有改变任何数值，n=200 的 seed1 失配是 N200OPT 既有的数值缺陷，不是本变体引入。
- 运行期 UB 未超限（`InitBuffer` 无断言、进程 `[SUCCESS]` 退出）：n=200 ⇒ `aRows=32, blkRows=80, tBktFloats=32,000`
  ⇒ `ubFloats = 6400 + 32000 + 4960 + 200 + 8 + 16 + 1248 = 44,832 floats = 179,328 B ≤ 188,416 B`（95.2%）。
- 内存：n=200 b=1 单跑通过（VP-608 坑：b=2 会撞 ~9 GB 墙），故未降 batch。

## 原始输出
- `evidence/j4-sim-n200-seed5.txt`、`evidence/j4-sim-n200-seed1.txt`（check_sim 完整输出）
- `/tmp/vm3-VP-614-sim/run-seed5.log`、`run-seed1.log`（编译 + 仿真全过程，含 4 个 sim 进程 `[SUCCESS]`）
