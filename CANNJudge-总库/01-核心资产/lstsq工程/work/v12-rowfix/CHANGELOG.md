# v12-rowfix · CHANGELOG（2026-10-18）

## 结论（一句话）

修 `tRow` / `tT` 两个 UB buffer 的容量假设：它们被 A 转置（8·n 元素）与 B 转置（8·k 元素）**共用**，
但原实现只按 A 的 8·n 分配 ⇒ `k > n+1` 时 UB 越界（本地 CPU 仿真：`CheckDataCopyPadTensorSizeOverflow` /
`SetValue index is 136, data len 136`，SIGABRT，solution 全 0）。改为按 `max(8n, 8k)` 分配。

## 来源

- W6 `L-20`（四边界组合仿真，FAIL 且伴真实 DMA 越界）、`L-15`（B_n1 SIGABRT）独立命中同一根因；
- `L-01` 坑 1 / `L-04` 坑 2 均记录了 `--k=64` 基线 FAIL（"既有 tRow 分配缺陷"），未修。

## 基线

`work/v10-print/code`（平台 sid `6ad33972193e507d8e9f3e25`，status=Wrong Answer，
c0 pr=1 Pass / c11 pr=0.99875 / 其余 pr=0）。**只改 UB 容量两行**，其余（含 3 处 PRINTF 探针）与 v10-print 完全一致。

## 改动（op_kernel/linalg_lstsq.cpp，行 ~57-70）

| buffer | 原 | 新 |
|---|---|---|
| `tRow` | `((R*mN+7)&~7) * 4 + 32` 字节 | `max(alignUp8(R*mN), alignUp8(R*mK)) * 4 + 32` |
| `tT` | `(alignUp8(R)*mN) * 4 + 32` 字节 | `max(alignUp8(R)*mN, alignUp8(R)*mK) * 4 + 32` |

UB 预算（最坏 n=384,k=64，m=768）：tRow/tT 各 12.3 KB，tCol/tC/tV/tX 各 3.1 KB，tSol 98.3 KB
⇒ 合计 ~135.5 KB < 196.6 KB（Ascend910B1 `ub_size`，L-03 实测口径），余量 ≥ 61 KB。

## 本地验收（tikicpulib CPU 仿真，判据 1e-4 + 1e-4·|want|）

| case | 基线（v10-print） | v12-rowfix |
|---|---|---|
| g1 `32,16,4` | PASS（未跑本版） | **PASS** sol=3.298e-06 margin=0.013 |
| g2b `128,64,4` | — | **PASS** sol=5.390e-04 margin=0.057 |
| **k64n16 `32,16,64`** | **FAIL**（ubRow DataCopyPad overflow，bad_sol=1024） | **PASS** sol=1.420e-04 margin=0.158 |
| **n1k4 `64,1,4`** | **FAIL**（DMA 需 128B 实有 64B） | **PASS** sol=1.821e-07 |
| batch3 `64,32,4,b=3` | — | **PASS** sol=5.870e-05 margin=0.038 |
| g3b `512,256,4` | — | **PASS** sol=3.292e-04 margin=0.305 |
| g3a `768,384,4` | rel=1.3e-03（L-04 记录，PASS） | **PASS** sol=1.298e-03 margin=0.286（117.3s） |

证据：`evidence/log-*.summary.txt`。原始日志：`/tmp/vm3-v12/log-*.txt`（易失）。

## 复现

```bash
S=/tmp/vm3-v12/fix; rm -rf /tmp/vm3-v12; mkdir -p /tmp/vm3-v12/fix
cp -r /home/wzh/go/cannjudge/lstsq/{submit,local} /tmp/vm3-v12/fix/
cp /home/wzh/go/cannjudge/lstsq/work/v12-rowfix/code/op_kernel/linalg_lstsq.cpp \
   /tmp/vm3-v12/fix/submit/code/op_kernel/linalg_lstsq.cpp
cd /tmp/vm3-v12/fix && NPUCHK_MAX_MB=64 LSTSQ_CPU_SIM_OUT=/tmp/vm3-v12/build-fix \
  bash local/cpu_sim/build_and_run_lstsq.sh --m=32 --n=16 --k=64
```

## 回滚

`work/v10-print/code`（提交前已在平台验证过 WA、不 RE）。

## 真机待验（第一发）

- 假设：平台至少一个 testcase 的 `k > n+1`，其 pr=0 由本 UB 越界导致。
- 预测：命中 ⇒ 相应 case 由 pr=0 变 pr=1（若全部命中，status 从 WA 直接跳 Pass）。
- falsifies：若 12 个 case 的 pr 与 v10-print **逐位相同** ⇒ k 恒 ≤ n+1，该假设与平台症状无关，回滚转向精度（L-15 的 margin 表显示 G1/G2b 余量仅 1.3%/5.7%）。
