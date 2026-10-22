# J5 — 可提交目录与判定

## 1. 可提交目录（已产出，编译通过）

```
/home/wzh/go/cannjudge/eigh/work/W24-V608-nlargen/
├── op_kernel/linalg_eigh.cpp          # 154,991 B（基底 = vN200opt-20261020，md5 936c99bc）
├── op_kernel/linalg_eigh_tiling.h     # 与基线逐字节相同
├── op_kernel/tiling_key_linalg_eigh.h # 与基线逐字节相同
└── op_host/linalg_eigh.cpp            # = vN200opt host（needGmWs n>50 && n<=200，perCore 8n²+16n+256）
```

改动（仅 n>128 生效，n≤128 逐位不变）：
| # | 位置 | 改动 |
|---|---|---|
| 1 | `TfCtx` | 新增 `blkRows`（AB 行块行数；0 ⇒ 退化为逐行） |
| 2 | `M1DTridiagGm` ①② | 逐行 DMA → **BR 行块连续 DataCopyPad**（块读 / 块读-改-块写）；行内 j 升序、行间独立 ⇒ 数值逐位一致 |
| 3 | `Process()` | `aRows` n>128: 8 → **32**（A 搬入/Q 回写 25 → 7 次） |
| 4 | `Process()` | `blkRows` 按 UB 剩余预算计算（向下取整到 8）；`tBkt` 兼作 AB 行块缓冲（分时复用，取两者最大） |
| 5 | `Process()` | UB 守护改为**按实际 InitBuffer 核算**（n>128 不再虚报 n² Q；旧式在 n=256 虚报 277,728 B ⇒ 无条件 return） |

## 2. 编译与本地验证（可复现）

```bash
# 编译（等价 check_build.sh，指向 W24 目录）
source /home/wzh/go/ascend/cann/set_env.sh; A=$ASCEND_HOME_PATH
INC="-I$A/include -I$A/include/graph -I$A/tools/tikicpulib/include -I$A/compiler/tikcpp \
-I$A/compiler/tikcpp/tikcfw -I$A/compiler/tikcpp/tikcfw/impl -I$A/compiler/tikcpp/tikcfw/interface \
-I$A/asc/include -I$A/asc/impl/basic_api -I$A/asc/impl/adv_api -I$A/asc/impl/c_api -I$A/asc/impl/utils \
-Iop_kernel -Iop_host"
DEF="-DASCENDC_CPU_DEBUG=1 -D__CCE_KT_TEST__=1 -D__NPU_ARCH__=2201 -D_GLIBCXX_USE_CXX11_ABI=0"
GTYPES="-include $A/include/graph/c_types.h"
cd /home/wzh/go/cannjudge/eigh/work/W24-V608-nlargen
g++ -std=c++17 $INC $DEF $GTYPES -g -O0 -fsyntax-only op_kernel/linalg_eigh.cpp   # rc=0
g++ -std=c++17 $INC $DEF $GTYPES -g -O0 -fsyntax-only op_host/linalg_eigh.cpp     # rc=0
```
结果：**KERNEL_RC=0 / HOST_RC=0，0 error**（`evidence/build-kernel.log`, `evidence/build-host.log`）。

```bash
# CPU 仿真 n=200 batch=1（InitBuffer 超限会在此断言失败）
cd /home/wzh/go/cannjudge/eigh
EXTRA_DEF='-DEIGH_KERNEL_PATH="/home/wzh/go/cannjudge/eigh/work/W24-V608-nlargen/op_kernel/linalg_eigh.cpp"' \
  OUT=/tmp/vm3-VP-608-work/sim bash work/dstedc/sim/run.sh 200 1 0 5 /tmp/vm3-VP-608-work/out200.txt
PYTHONPATH=/home/wzh/go/pylibs python3 work/dstedc/sim/check_sim.py /tmp/vm3-VP-608-work/out200.txt
```
结果（seed=5）：**`pr_V=1.000000 mism=0/40000 反号列=0/200 λ_relmax=6.068e-08 PASS`**（`evidence/j3-sim-n200-seed5.txt`）。
- 运行期 UB 实际占用（n=200, blkRows=80）：`32·200 + 32,000 + 4,960 + 200 + 8 + 16 + 1,248 = 44,832 floats = 179,328 B` ≤ 188,416 B（95.2%）—— InitBuffer 未超限。
- 与 N200OPT 的已知失配（seed=1，pr_V=0.995075）保持同值（见下）。

## 3. 判定：**INCONCLUSIVE**（不得视作可提交的提分变体）

理由（每条都有量化证据）：
1. **预期时长仍超墙**：本变体只消除了 N200OPT 的 20.5 s/case DMA 开销，per-case 预期 **115–120 s**、整批 **405–420 s**；平台墙位于 181–412 s 之间（safe128 181 s 过、N200GM 412 s 挂）⇒ falsify ① 预期触发。
2. **数值侧另有阻断**：n=200 seed=1 在 N200GM/N200OPT 本地均为 `pr_V=0.995075`（197/40000 失配、1 列反号），非 1.0；本变体保持同值。⇒ 即使性能进墙，pr 也拿不到 1。
3. **无真机证据**：本实例禁止提交（§四 纪律 1），上述时长/数值结论均为「静态计数 + 本地仿真 + 真机历史值反解」，未经真机复测。
4. **平台计分口径**：score 需 12/12 全通过才非零；单攻 n=200 仍为 0 分。

**建议（下一波）**：不要再在 tridiag DMA 次数上做增量（已 40.6× 压缩，收益上限 20 s/case）。真正的墙是 **dlaed4 的 11.2 M 次随机 GM 标量 + merge 阶段 O(n³)**，需按 J2 §合并阶段 的 32 列块 × R 行块矩阵乘方案重写，并把 AB 全驻边界（n≤151）用于 129–151 档直接收益。
