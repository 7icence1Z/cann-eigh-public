# W24 · VP-606 · E1 — eigh n=50 的 2% 反号：deflation/EPS 阈值按 LAPACK 原值对齐

**判定：FAIL**（假设被否证） · node_id `eigh:vp-606-deflation-eps` · parent `eigh:cpu-sim-vs-real-eps-threshold`

## 假设
tc4/tc10（n=50,b=3）的 ~2% 反号来自 deflation 分类阈值边界（dlaed2 的 EPS 与 dlamch 原值链）；
把阈值按 LAPACK dsyevd 的原值/原判据（非跨数量级）对齐后，pr 从 0.9801/0.9804 → 1.0。

## J1 常量审计结论（偏差表全文见 instances/VP-606/evidence/J1_const_audit.md）
- **唯一偏离 LAPACK 原值的 deflation 常量是 `M1DDsteqr` 的 `EPS_F`（2^-53 vs DLAMCH_E=2^-52，严格 2×）与
  `EPS2F`（2^-106 vs EPS²=2^-104，严格 4×）**。
- `dlaed2`（eps=2^-52, TOL=8·eps·max）、`dlaed4`（4 处 eps·erretm）、`dlaed6`（4·eps·erretm）、`dlaev2`（无 eps）
  **全部等于 LAPACK 原值**；`dlasq` 链在本实现中不存在（走 dlaed0→dsteqr 分支，N/A）。
- 结构性缺项：`dsteqr` 的 ISCALE/ANORM/SSFMAX/SSFMIN/DLASCL 缩放段**整段未实现**（非阈值偏差）。
- 关键：**D1/D2 在 two-float 下永不触发**（阈值 1.11e-16 ≪ 可达精度 ~3.55e-15=2^-48，差 32×），
  即"对齐 LAPACK 原值"这一动作本身不可能改变任何数值轨迹。

## J2 本地复现（n=50, batch=3）
10 个正常分布×seed 组合（lcg/randn/pairs/widespec × seed 1–3/2–3）**全部 pr=1.000000、整列反号 0/50、元素级失配 0**；
反号位分布为空集。2 个极端分布（nearmerge/nearmerge gap=1e-7、clustered）输出 λ=nan、pr=0.000000（NaN 全崩，
非 ~2% 反号现象，且与 J1-D4 缺缩放段方向一致）。⇒ **J2 不满足（本地无法复现 ≥1% 反号）**。

## J3 变体（只改偏差项，≤6 处；diff 见 evidence/J3_diff_var{A,B}.txt）
| 变体 | 改动 | 本地 n=50 b=3 反号率 | pr_V |
|---|---|---|---|
| base | —（EPS_F=2^-53/2^-106） | 0.000% | 1.000000 |
| varA | EPS_F=2^-52, EPS2F=2^-104（LAPACK 原值） | 0.000% | 1.000000 |
| varB | EPS_F=2^-48, EPS2F=2^-96（two-float 可达精度，eps 语义对齐） | 0.000% | 1.000000 |
| varC（诊断，不提交） | EPS_F=1e-6, EPS2F=1e-12（跨 10 数量级） | 0.000% | 1.000000 |

varC 是死因裁决实验：即使把 dsteqr deflation 阈值放宽 10 个数量级，本地仍 0 反号 ⇒
**该判据不是本地失配的活跃杠杆**（CHANGELOG 第 13 轮 C3 的"尚未裁决"由此闭合）。

## J4 判定
反号率变化 = 0%（0.000% → 0.000%），**下降 0% < 50% ⇒ FAIL，不产出可提交目录**。
死因两条：① 基准本地反号率本就是 0，无可下降空间（CPU two-float 仿真 ≠ 真机 f32）；
② 唯一偏差项（dsteqr EPS_F/EPS2F）在 two-float 下永不触发，跨量级放宽亦然 ⇒ 阈值不是杠杆。

## J5 判读表（tc4/tc10 = (50,3)，7500 元素；编号口径见注）
| 变体 | 对 tc4 pr（平台现 0.9801，失配 149/7500） | 对 tc10 pr（平台现 0.9804，失配 147/7500） | 依据 |
|---|---|---|---|
| base（2^-53/2^-106） | 不变 | 不变 | 基线 |
| varA（LAPACK 原值 2^-52） | **不变** | **不变** | 本地 0→0；且 CHANGELOG 记 2^-53→2^-52"已修但无害" |
| varB（2^-48 可达精度） | **不变** | **不变** | 本地 16× 放宽 0→0 |
| varC（1e-6，诊断） | **不变** | **不变** | 本地 10 数量级放宽 0→0 |
| 参照：DLAMCH_E→1e-8 平台实测 `6acf58cbaad397b6d9c542f9` | 逐位不变 | 逐位不变 | CHANGELOG 2026-10-14 |

注：CHANGELOG 平台 pr 序列 `[1.0,0.9336,0,1.0,0.9801,0,1.0,0.9453,0,1.0,0.9804,0]` 中 0.9801/0.9804 位于下标 5/11，
任务书称 tc4/tc10 —— 两种编号口径指向同一对 (50,3) 用例（KB 卡 `eigh:tc4-tc10-n25-refuted` 已定 (50,3)）。

## 复现
```bash
cd /home/wzh/go/cannjudge/eigh
export PYTHONPATH=/home/wzh/go/pylibs
SIM_A_DIST=lcg bash work/dstedc/sim/run.sh 50 3 0 1 /tmp/o.txt          # 基准（编译 submit/code）
EXTRA_DEF='-DEIGH_KERNEL_PATH="/tmp/vm3-VP-606-eps/varB-tf48/op_kernel/linalg_eigh.cpp"' \
  OUT=/tmp/vm3-VP-606-eps/buildB bash work/dstedc/sim/run.sh 50 3 0 1 /tmp/oB.txt
python3 work/dstedc/sim/probe_report.py /tmp/oB.txt
```
