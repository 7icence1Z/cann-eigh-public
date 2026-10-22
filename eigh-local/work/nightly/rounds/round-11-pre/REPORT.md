# Round 11 — 执行报告

**裁决: 不落地任务书方案（REJECT-BY-EVIDENCE）。`submit/code` 零改动。**

## ① 改了什么

**没有改动 `submit/code` 下任何文件。** 改动前后 md5 完全一致：

```
abfbf42cd09d5362dc28f8d2bed54929  submit/code/op_kernel/linalg_eigh.cpp
abfbf42cd09d5362dc28f8d2bed54929  work/nightly/rounds/round-11-pre/linalg_eigh.cpp.kernel.pre
1fb812a45f841143e64513a07735853d  submit/code/op_host/linalg_eigh.cpp
1fb812a45f841143e64513a07735853d  work/nightly/rounds/round-11-pre/linalg_eigh.cpp.host.pre
```

本轮产出（全部在允许的 `work/nightly/` 内）：
- `work/nightly/rounds/round-11-pre/` — 改动前完整备份（kernel + host）
- `work/nightly/rounds/round-11-pre/FINDINGS.md` — 证否证据链
- `work/nightly/rounds/round-11-pre/REPORT.md` — 本报告
- `work/nightly/state/r11probe/` — 探测脚本 `colnorm.py` + 原始仿真输出 `p*.txt` / `f*.txt`

## ② 本地验收结果

按任务书第 3、4 步逐字执行。

**(a) `bash submit/check_build.sh` → exit 0**
```
[1] kernel 语法编译
    ✅ kernel 语法 OK
[2] host 语法编译
    ✅ host 语法 OK
EXIT=0
```
（stderr 仅为 CANN SDK 自带的 `-Wformat` 既有告警，非本次引入。）

**(b) `verify.py gate` → 全绿**
```
syntax ok: True
  n=16 b=1 ok=True pr_min=1.0 FAIL_lines=0
  n=15 b=1 ok=True pr_min=1.0 FAIL_lines=0
  n=50 b=3 ok=True pr_min=1.0 FAIL_lines=0
GATE OK: True
```

**(c) 任务书验收标准 1–4 项（含大 n 形状）实测**
```
n=64  b=1  pr_V=1.000000 mism=0/4096  PASS
n=96  b=1  pr_V=1.000000 mism=0/9216  PASS
n=128 b=16 全部 16/16 batch PASS，mism=0/16384
n=200 b=1  走 guard return（列范数=0.000000，零向量），无 Trap、无越界
```

**(d) 关键证否实验（决定本方向命运）**

用验收所用的同一 oracle（CPU 仿真）测**未修改** kernel 的 Q 列范数：

| n | max\|colnorm-1\| | 超 5e-5 的列 | max\|QᵀQ−I\| | max_resid | pr |
|---|---|---|---|---|---|
| 15 | 2.458e-08 | 0/15 | 4.917e-08 | 8.006e-08 | 1.000000 |
| 16 | 2.051e-08 | 0/16 | 4.101e-08 | 8.721e-08 | 1.000000 |
| 50 | 1.679e-08 | 0/50 | 3.358e-08 | 1.666e-07 | 1.000000 |
| 64 | 1.448e-08 | 0/64 | 2.897e-08 | 2.360e-07 | 1.000000 |
| 96 | 9.802e-09 | 0/96 | 1.960e-08 | 2.784e-07 | 1.000000 |
| 128 | 1.163e-08 | 0/128 | 2.326e-08 | 3.023e-07 | 1.000000 |

## ③ 是否成功

**执行成功，但方式是「拒绝落地一个会被证否的方案」，而非产出代码。**

任务书第 5 步规定：「若本地验收不过，回退你的改动并报告失败原因」。
实测结论是该方案的**触发分支恒不进入**（见下），落地将是一个比特级 no-op，
却需引入 Vector/Scalar 混用冒险并触碰既有全绿路径。故按红线
「只做这一个方向」选择零改动，把失败原因与证据交回主控。

## ④ 失败原因（三条独立证据）

**证据 1 — 触发条件在本代码库恒不成立。**
方案的全部行为由 `|s_j - 1.0f| > 5e-5f` 门控。实测该量在 n≤128 全形状上
最大值 **2.458e-08**，比 5e-5 小三个数量级，比审核约束收紧后的 1e-6
还小两个数量级。**触发分支一次都不会执行 ⇒ 净改动为零。**
任务书所称「n=128 末列范数 1.066/1.399」在本仓库任何 n/batch/seed
下均无法复现。

**证据 2 — 目标失分点与本方向无关。**
12 点中 4 个全 0 点（tc2/5/8/11）实测列范数 = 0.000000，即**零向量**，
是 `n>128` guard 的 `return` 后果，不是归一化缺失。方案被明确要求
「不改 n>128 规模守卫」，故对这 33.3% 的分值**结构性零收益**；
对 4 个已 1.0 点要求零触碰；剩下 4 个 .93–.98 点在本地 pr=1.000000、
范数/正交性均 1e-8 级，**无对象可修**。

**证据 3 — 病因假设与修复手段不匹配（与四位批评者一致）。**
范数异常只证明「列未归一」，不证明方向正确。事后 Gram-Schmidt 只改变
列模长与列间正交性、**不改变列方向**，因此不能修复 `A q = λ q`；
若病因是 dstedc/回溯的算法或索引错位，GS 只会产出「满足正交判据但
破坏特征方程」的假向量，重建/残差判据照挂。gemini 审核者
（pass=True 的那条裁决）给出 REJECT 即基于此，另两位批评者亦 REJECT。

**附带：阈值自洽性。** 方案触发阈值 5e-5 与自身验收判据 1e-6 之间存在
(1e-6, 5e-5) 的漏修区间 —— 批评者共识，已复核成立。

## 唯一可能超过 73.32% 的方向（供主控，本轮未执行）

必须解除 `n>128` 约束让 n=200/256 走通分治链。硬障碍是 UB 容量：
n=256 时单个 n×n float = 256KB > 188416B 可用 UB，故 n>128 只能驻 GM。
第 10 轮已试（n>128 改走 GM），但被 4 位批评者一致 REJECT（workspace
总预算无封顶 → n=512 约 606MB OOM；UB 检查拆分依据不足），执行体亦未产出改动。
可行版本需同时满足：workspace 按**总预算硬封顶 + 超限回退旧 guard**、
n×n 缓冲确实改驻 GM（不能只跳过检查）、并补 n=129/200/256/512 及
batch 上界的边界回归。本轮这个已证否的兜底方向不构成其中任何一环。
