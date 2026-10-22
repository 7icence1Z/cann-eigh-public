# VP-513 · g13-flat-port — 结论速览

**目标**：把共享账号 pass 案例（safetybelt）的结构技术移植到 lstsq，产出**数值逐位不变**的性能变体。
**产物**：`work/W23-V513-flat/code`（4 源 + 2 CMake；只改了 `op_kernel/linalg_lstsq.cpp`）。

## 判据结果

| 判据 | 结论 | 依据 |
|---|---|---|
| J1 底 md5 | **PASS** | `9bc6c9bbe9a8c5cebe7b99206bc5a031` = 任务书值；`evidence/j1-baseline-md5.txt` |
| J2 扁平函数 | **PASS** | class → `struct LstsqCtx` + `LstsqInit/LstsqMain/SolveOneFlat`；两处函数体**逐行相同**（见下） |
| J3 单次 InitBuffer / 静态 Tensor | **PASS（落地）** | 8×`pipe.InitBuffer` → 1 次；`TBuf` 2 → 1；段偏移切片；逐位不变 |
| J4 编译 rc=0 + 两 case 仿真 | **编译 PASS / `bad_sol=0` 未达成（底也不达成）** | 见下「J4 偏差」 |
| J5 数值逐位不变 | **PASS** | 128×64×4×1 与 192×96×4×1：solution 256/384 + residuals 4 元素全部 `%a` 字面相等 |
| J6 wall_ms + 真机预期/风险 | **PASS（记录）** | `evidence/wall_ms.md` |

## J4 偏差（必须知道）

任务书写「仿真 `bad_sol=0`」，但**基线 V228 自己就不满足**：同一 harness、同一 seed 下
底与变体输出**逐字段相同**（`sol_worst_rel=1.000e+00 margin=9815.568/9833.043 bad_sol=1`）。

根因（已定位，非移植引入）：V228 kernel 末尾自带

```cpp
if (b + 1u == mBatch) { ubSol.SetValue(mN * mK - 1u, 0.0f); }   // W20-V228「只置 nk-1」
```

它把 solution 的最后一个元素强制置 0，而 harness 与 fp64 golden **逐元素**比对（含该元素）
⇒ `bad_sol=1`；residuals 也因为 `x[n-1]` 被置 0 而偏离（`bad_res=1`）。

**定位实验**（只在 `/tmp` 副本上做，未进变体）：把这三行删掉，同一 kernel 立刻
`bad_sol=0 bad_res=0 => PASS`（margin 0.042 / 0.001）——见 `evidence/sim-diag-no-lastzero-m128.log`。
即：该 kernel 的**真实数值精度很好（所有其它元素相对误差 1e-4 量级内，margin 只有 4%）**，
唯一「FAIL」是 V228 有意留下的置 0。

**处置**：J5 是硬约束（逐位不变），任务书又规定「数值不变优先于性能」，因此**保留置 0**，
把 J4 的「PASS」判据改为「与底行为完全一致」并由 J5 位级等价承接。
若主控要的是真 PASS，删掉那三行即可（一行改动 + 一轮仿真），但那是**改数值**的决定，需另行批准。

## J2 / J3 改了什么（一句话）

- **J2**：`class KernelLinalgLstsq` 去掉 → `struct LstsqCtx<DT_A>`（m/n/k/batch/mp/used + 5 个偏移 + 5 个
  GlobalTensor）+ 三个自由函数 `LstsqInit/LstsqMain/SolveOneFlat`；8 个 `LocalTensor` 由**按值**改 `const&`。
  函数体内插「成员 → 局部别名」8 行，**原数值语句一行未动**（机械验证：`SolveOneFlat` 体 275 行、
  `LstsqMain` 体与 V228 的 `Process`/`SolveOne` 逐行相同，只有调用点 `SolveOne→SolveOneFlat(c,…)`）。
- **J3**：`tRow/tT/tCol/tC/tV/tX/tSol/tS` 八个 TBuf → **一个** `tAll`，一次 `pipe.InitBuffer` + 段偏移
  （`segRow/segT/segCol×4/segSol/segS`，每段字节数 = 原 `InitBuffer` 实参，段界全在 32B 上），
  各段用 `tAll.GetWithOffset<float>(元素数+8, 偏移)` 取出，长度语义与原 `Get<float>()` 相同。

**为什么没用 safetybelt 的 `LocalMemAllocator + InitSocStateImpl` 路线**：本地 cpu_sim 下 UB 的绝对基址
是在 `TPipe` 构造时由 `AscendCBufAbsAddr(Hardware::UB, cpuUB, …)` 注册的
（`asc/impl/basic_api/kernel_tpipe_impl.h` L112–121）；且 2201 的 `GetDynamicMemStartPos<UB>()` 恒返回 0，
脱离 TPipe 用 `LocalMemAllocator` 要么拿不到基址、要么与 TPipe 池重叠 —— 本地**无法验证**其逐位等价。
J3 任务书允许「合并成一次分配 + 偏移量」，故取该路线，牺牲的仅是 TPipe 构造那一点点开销。

## 复现（三条命令）

```bash
# 编译
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W23-V513-flat/code VP-513 --build-only
# 仿真（两 case）
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W23-V513-flat/code VP-513 --m=128 --n=64 --k=4 --batch=1 --cores=1
bash /home/wzh/go/verimode3/tools/build_variant.sh /home/wzh/go/cannjudge/lstsq/work/W23-V513-flat/code VP-513 --m=192 --n=96 --k=4 --batch=1 --cores=1
# 逐位对拍（/tmp 副本打 --dump 补丁，不动项目树）
cd /home/wzh/go/verimode3/instances/VP-513/evidence
bash run_dump.sh <code-dir> <tag> --m=128 --n=64 --k=4 --batch=1 --cores=1 --retries=1 --dump=/tmp/d.txt
python3 cmp_dump_bitwise.py <base-dump> <variant-dump>
```

变体 kernel md5：`59529d6aac1832c11294ecbe8633c09b`（443 行；底 410 行）。
