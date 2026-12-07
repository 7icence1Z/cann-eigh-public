#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""bench.py —— eigh 算法级性能基准框架（W5 交付件）

口径来源：`docs/架构契约-官方原型.md`
  §5   单矩阵运算模型（UB 全驻 / GM 分块 / 旋转公式 / round-robin 配对）
  §6   正交性硬约束（Q 重正交）
  §9   性能指标口径表（sweeps / rotations / flops / gm_bytes / ub_peak /
       cpu_wall_ms / est_npu_ms）+ 冻结 n 扫描点

设计原则
--------
1. **复用 `ref/jacobi_ref.py`** 作为唯一求解引擎（不另写求解算法）；
   用例构造复用 `ref/gen_cases.py` 的分布与种子约定，保证与 pi 的结果可比。
   ⚠️ 该文件在本次基准执行期间被其他执行体改动过（API 由 `reorth=` 换成
   `q_dtype=`）→ 本脚本用 **签名自适应** 调用它，并把引擎 sha256 写入结果 meta，
   这样"哪一版引擎跑出的数"永远可追溯。
2. **真值 vs 估算严格分层**（契约 §9 的"是否真值"列）：
   - 真值（计数）：sweeps / rotations / flops / gm_bytes / ub_peak
   - ⚠️ 非真机（仅相对比较）：cpu_wall_ms（Python 墙钟，**不是** NPU 时间）
   - ⚠️ 估算（理论建模，全部假设写在 ASSUMPTIONS 里）：est_npu_ms / 重正交 FLOPs
3. 正交性修复有 **两条互斥路线**，本基准都测：
   (a) `q_dtype=fp64`：Q 累积用 fp64（ref 现默认）→ 精度最好、成本最高
   (b) `q_dtype=fp32` + 末尾一次重正交（契约 §6 要求的 MGS）→ 便宜、余量小
4. 每个 n 点给出 PASS/FAIL（三项判据，契约 §2）。

用法
----
    PY=/home/wzh/go/cannjudge/pyvenv/bin/python
    $PY work/perf/bench.py              # 全量（含 n=512），输出 json + md
    $PY work/perf/bench.py --quick      # 冒烟（跳过 n≥256 与重实验）
    $PY work/perf/bench.py --no-md      # 只出 json

产物（只写 work/perf/）：bench_results.json / bench_table.md
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import platform
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------- 路径/引擎
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                      # <repo>/eigh
REF_DIR = ROOT / "ref"
if str(REF_DIR) not in sys.path:
    sys.path.insert(0, str(REF_DIR))

import jacobi_ref as jr                        # noqa: E402  官方参考引擎（会变！）
import gen_cases as gc                         # noqa: E402  用例分布约定
import vec_jacobi as vj                        # noqa: E402  W5 自带向量化等价实现

try:
    import scipy
    SCIPY_VER = scipy.__version__
except Exception:                              # pragma: no cover
    SCIPY_VER = None

F32 = np.float32
F64 = np.float64

# --------------------------------------------------------------- 冻结参数
TOL = 1e-6                 # 契约 §3.1 内部默认 tol
MAX_SWEEPS = 100           # 契约 §3.1 内部默认 maxSweeps
UB_N_MAX = 128             # 契约 §5.1：ubMode 切换边界
SCAN_NS = [1, 2, 8, 32, 64, 96, 100, 128, 129, 192, 256, 512]      # §9 冻结，不得改
MGS_NS = [64, 96, 100, 128, 192, 256, 512]                          # 任务 3 指定
GATE_ORTH = 1e-4           # ‖QᵀQ−I‖_F ≤ 1e-4
GATE_RECON = 1e-4          # ‖A_eff−QΛQᵀ‖_F ≤ 1e-4·‖A_eff‖_F
GATE_LAM_ATOL = GATE_LAM_RTOL = 1e-4
SEED_BASE = 20261010       # 与 ref/gen_cases.py 一致（跨进程可复现）
Q_MODES = ("fp32", "fp64")             # Q 累积精度（正交性修复路线 a/b 的自变量）
REORTH_METHODS = ("none", "mgs32", "mgs32x2", "mgs64", "cholqr2_fp64")
PRIMARY = ("fp32", "mgs32")            # 主口径 = 契约 §6 路线（纯 fp32 + 一次 MGS）

# ---------------------------------------------- 硬件假设（全部为假设值！）
# 唯一目的是给出 est_npu_ms 这一 ⚠️ 估算指标；真机必须用 msprof 替换。
ASSUMPTIONS = {
    "AIV_CORES_MAX": {
        "value": 48,
        "note": "⚠️假设：910B 每 AI Core 2 个 AIV → GetCoreNumAiv()=48（24×2）。"
                "需以真机 GetCoreNumAiv() 实测替换。",
    },
    "AIV_FP32_FMA_PER_CYCLE": {
        "value": 64,
        "note": "⚠️假设：单 AIV 每 cycle 64 次 fp32 FMA（=256B/cycle 向量宽 / 4B）。"
                "需以 msprof 实测吞吐替换；敏感度见表 H。",
    },
    "AIV_CLK_HZ": {"value": 1.8e9, "note": "⚠️假设：AIV 标称频率 1.8 GHz。"},
    "COMPUTE_EFF": {
        "value": 0.30,
        "note": "⚠️假设：真实 kernel 向量流水效率 30%（含访存等待/调度/标量开销）。",
    },
    "HBM_BW_BYTES_PER_S": {
        "value": 1.6e12,
        "note": "来自契约 §5.2 的 910B HBM ~1.6TB/s（项目内给定值，非我实测）。",
    },
    "HBM_EFF": {"value": 0.70, "note": "⚠️假设：HBM 有效带宽效率 70%。"},
    "PERCORE_GM_BW_BYTES_PER_S": {
        "value": 16e9,
        "note": "⚠️假设：单核 DataCopy 有效 GM 带宽 16 GB/s（远低于 HBM 峰值；"
                "单核时延口径用它）。需 msprof 校准，敏感度见表 H。",
    },
    "UB_USABLE_BYTES": {
        "value": 184 * 1024,
        "note": "契约 §5.1（910B 实测）UB 可用 184 KB。",
    },
    "FP64_RATE_FRACTION": {
        "value": 0.25,
        "note": "⚠️假设：fp64 向量吞吐 = fp32 的 1/4（Ascend 向量单元 fp64 通常远慢于 "
                "fp32，且无 fp64 Cube）。仅用于给 fp64 路线（q_dtype=fp64 / CholQR2-fp64）"
                "一个量级参考；真机须以 msprof 实测替换。",
    },
    "UB_STRIP_BUFFERS_K": {
        "value": 3,
        "note": "⚠️假设：分块模式 UB 同时驻留的 R×n 条带数 k=3（A 条带 + Q 条带 + "
                "临时/回写条带）。契约 §5.2 只给 `R·n·4·k` 未定 k，需与 W2 kernel 对齐。",
    },
}


def _hv(key):
    return ASSUMPTIONS[key]["value"]


# ---------------------------------------------------------- 引擎能力探测
def _engine_provenance():
    p = Path(jr.__file__)
    raw = p.read_bytes()
    params = list(inspect.signature(jr.jacobi_eigh).parameters)
    if "q_dtype" in params:
        api = "q_dtype"
    elif "reorth" in params:
        api = "reorth"
    else:
        api = "unknown"
    return {
        "file": str(p.relative_to(ROOT)),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
        "mtime_utc": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat(),
        "params": params,
        "api_generation": api,
        "note": "⚠️ ref/jacobi_ref.py 不在 W5 写域内，且本次执行期间被改动过；"
                "此 sha256 用于锁定'本结果对应哪一版引擎'。",
    }


ENGINE = _engine_provenance()
ENGINE_PARAMS = set(ENGINE["params"])
ENGINE_NAME = "vec"          # 由 run() 设定：'vec' | 'ref'
_Q_DT = {"fp32": F32, "fp64": F64}


def _file_provenance(path):
    p = Path(path)
    raw = p.read_bytes()
    return {"file": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(raw).hexdigest(),
            "size_bytes": len(raw),
            "mtime_utc": datetime.fromtimestamp(p.stat().st_mtime, timezone.utc).isoformat()}


VEC_PROV = _file_provenance(Path(vj.__file__))


def loadavg():
    try:
        return round(os.getloadavg()[0], 2)
    except Exception:                                   # pragma: no cover
        return None


def engine_solve(A, uplo, q_mode, tol=TOL, max_sweeps=MAX_SWEEPS, engine=None):
    """引擎调用。engine='vec'（默认，本基准主用）或 'ref'（对拍用）。

    ⚠️ 两者都必须**显式**给 reorth：新版 ref 的 `reorth` 默认 True（每 sweep 末
    Newton-Schulz 重正交），若照默认调用，"不做重正交"的对照基线会被引擎悄悄污染。
    """
    engine = engine or ENGINE_NAME
    if engine == "vec":
        return vj.jacobi_eigh_vec(A, uplo=uplo, tol=tol, max_sweeps=max_sweeps,
                                  dtype=F32, q_dtype=_Q_DT[q_mode], reorth=False,
                                  return_info=True)
    kw = {"q_dtype": _Q_DT[q_mode]} if "q_dtype" in ENGINE_PARAMS else \
         {"reorth": False} if "reorth" in ENGINE_PARAMS else {}
    if "reorth" in ENGINE_PARAMS:
        kw["reorth"] = False
    return jr.jacobi_eigh(A, uplo=uplo, tol=tol, max_sweeps=max_sweeps,
                          dtype=F32, return_info=True, **kw)


# =========================================== 引擎等价性对拍（任务书硬要求）
def verify_engine_against_ref(ns=(8, 16, 32, 64, 100), seed_idx=0,
                              cfgs=("fp32", "fp64"), lam_tol=1e-5):
    """把 vec 引擎与 ref 引擎在同一用例上逐配置对拍。

    通过标准（任务书）：**sweeps 完全一致** 且 **λ 最大绝对差 ≤ 1e-5**（n=64 必查，
    本函数对每个 n 都查）。orth 只作参考（Q 在退化子空间上不唯一，允许 ~10% 偏差）。
    """
    rows, ok = [], True
    for n in ns:
        A, _, _ = build_case(n, 1, "L", "random", seed_idx)
        for q_mode in cfgs:
            t0 = time.perf_counter()
            w1, Q1, i1 = engine_solve(A, "L", q_mode, engine="ref")
            t_ref = time.perf_counter() - t0
            t0 = time.perf_counter()
            w2, Q2, i2 = engine_solve(A, "L", q_mode, engine="vec")
            t_vec = time.perf_counter() - t0
            dlam = float(np.max(np.abs(np.asarray(w1, F64) - np.asarray(w2, F64))))
            o1 = float(np.max(jr.orthogonality_error(Q1)))
            o2 = float(np.max(jr.orthogonality_error(Q2)))
            same_sw = (int(i1["sweeps"]) == int(i2["sweeps"]))
            good = bool(same_sw and dlam <= lam_tol)
            ok = ok and good
            rows.append({"n": n, "q_mode": q_mode,
                         "sweeps_ref": int(i1["sweeps"]), "sweeps_vec": int(i2["sweeps"]),
                         "sweeps_match": same_sw, "dlam_max": dlam,
                         "lam_tol": lam_tol, "lam_pass": bool(dlam <= lam_tol),
                         "orth_ref": o1, "orth_vec": o2,
                         "orth_rel_dev": abs(o2 - o1) / max(o1, 1e-300),
                         "cpu_wall_ref_ms": t_ref * 1e3, "cpu_wall_vec_ms": t_vec * 1e3,
                         "speedup": t_ref / max(t_vec, 1e-12), "pass": good})
    return {"rows": rows, "all_pass": bool(ok),
            "criteria": "sweeps 完全一致 且 max|Δλ| ≤ 1e-5（任务书要求）",
            "ref_sha256": ENGINE["sha256"], "vec_sha256": VEC_PROV["sha256"],
            "note": "Q 在退化子空间上不唯一 → 只对拍 sweeps 与 λ；orth 仅作参考。"}


# =============================================================== 用例构造
def case_name(n, batch, uplo, seed_idx, kind):
    return f"n{n:03d}_b{batch:02d}_{uplo}_{kind}_garbage_s{seed_idx}"


def build_case(n, batch=1, uplo="L", kind="random", seed_idx=0):
    """确定性用例构造（与 ref/gen_cases.py 同分布、同种子约定）。

    - random     : rand_sym，entries ~ N(0,1/n)（谱半径 ~2），fp32
    - degenerate : 近简并谱（相邻间隔 ~1.3e-4·scale），题面最坏间隔
    未选中三角注入 1e30 垃圾值（契约 §2），强制"只读选中三角"。
    """
    name = case_name(n, batch, uplo, seed_idx, kind)
    seed = (SEED_BASE + zlib.crc32(name.encode()) % 100000 + seed_idx * 7919) & 0x7FFFFFFF
    rng = np.random.default_rng(seed)
    if kind == "random":
        A64 = gc.rand_sym(n, batch, rng)
    elif kind == "degenerate":
        A64, _, _ = gc.degenerate_diag_perturb(n, batch, rng)
    else:
        raise ValueError(kind)
    A32 = np.asarray(A64, dtype=F32)
    return gc.inject_garbage(A32, uplo), seed, name


# =========================================================== 重正交实现（MGS）
def mgs_reorth(Q, internal=F64, passes=1):
    """Modified Gram-Schmidt 重正交（按列，batch 维向量化）。

    列 j：v = q_j − Σ_{i<j} (q_iᵀ v) q_i ；q_j = v/‖v‖
    这里是**一次性重正交**（Q 已近正交，不是从原始向量组做正交化）。

    internal: 内部精度。fp32 → 真机廉价方案（纯 fp32 向量，无需 fp64 单元）；
              fp64 → 与 CholQR2 同口径。
    返回：与输入同 dtype（**落回输出精度 = fp32**，契约 §2 输出即 float32）。
    """
    Q = np.asarray(Q)
    out_dtype = Q.dtype
    squeeze = (Q.ndim == 2)                      # 支持 (n,n) 与 (B,n,n)
    if squeeze:
        Q = Q[None]
    n = Q.shape[-1]
    if n <= 1:
        out = Q.astype(out_dtype, copy=True)
        return out[0] if squeeze else out
    V = np.array(Q, dtype=internal, copy=True)
    for _ in range(passes):
        for j in range(n):
            v = V[:, :, j]
            nrm = np.sqrt((v * v).sum(axis=1))
            nrm = np.maximum(nrm, np.finfo(internal).tiny)
            q = v / nrm[:, None]
            V[:, :, j] = q
            if j + 1 < n:
                tail = V[:, :, j + 1:]
                proj = np.einsum("bk,bkm->bm", q, tail)      # qᵀV（投影）
                tail -= q[:, :, None] * proj[:, None, :]     # 就地消去
    out = V.astype(out_dtype)
    return out[0] if squeeze else out


def cholqr2_reorth(Q, internal=F64, passes=2):
    """CholQR2 重正交（G=QᵀQ=LLᵀ → Q←Q L^{-T}，两遍二次收敛）。

    ⚠️ 原 `ref/jacobi_ref.py::reorthonormalize` 提供此实现；该函数已随 ref 改版
    被移除，本基准**自带一份**以保持"重正交方法对比"完整（算法与 ref 旧版一致）。
    返回同上：落回输入 dtype。
    """
    Q = np.asarray(Q)
    out_dtype = Q.dtype
    squeeze = (Q.ndim == 2)
    if squeeze:
        Q = Q[None]
    n = Q.shape[-1]
    if n <= 1:
        out = Q.astype(out_dtype, copy=True)
        return out[0] if squeeze else out
    Qf = np.asarray(Q, dtype=internal).copy()
    eye = np.eye(n, dtype=internal)
    for _ in range(passes):
        G = Qf.swapaxes(-1, -2) @ Qf
        G = (G + G.swapaxes(-1, -2)) * 0.5                 # 对称化去噪
        jitter = 0.0
        L = None
        for _try in range(6):
            try:
                L = np.linalg.cholesky(G + jitter * eye)
                break
            except np.linalg.LinAlgError:
                jitter = max(jitter * 16, 1e-14)
        if L is None:
            break
        Qf = Qf @ np.linalg.inv(np.swapaxes(L, -1, -2))     # Q L^{-T}
    out = Qf.astype(out_dtype)
    return out[0] if squeeze else out


def reorth_apply(Q, method):
    """按名字施加重正交；返回 (Q_new, 方法元数据)。method='none' 时原样返回。"""
    if method == "none":
        return Q, None
    if method == "mgs32":
        return mgs_reorth(Q, internal=F32, passes=1), {"algo": "MGS", "internal": "fp32", "passes": 1}
    if method == "mgs32x2":
        return mgs_reorth(Q, internal=F32, passes=2), {"algo": "MGS", "internal": "fp32", "passes": 2}
    if method == "mgs64":
        return mgs_reorth(Q, internal=F64, passes=1), {"algo": "MGS", "internal": "fp64", "passes": 1}
    if method == "cholqr2_fp64":
        return cholqr2_reorth(Q, internal=F64, passes=2), {"algo": "CholQR2", "internal": "fp64", "passes": 2}
    raise ValueError(method)


# ============================================================== FLOP 计数
def pairs_per_sweep(n):
    """一个 sweep 内**实际执行**的旋转对数（从真实 round-robin 配对表数出来，
    不是照抄公式）。契约 §5.3：必须与 ref::_round_robin_rounds 逐对同序。"""
    return int(sum(int(p.size) for (p, _q) in jr._round_robin_rounds(n)))


def flops_per_rotation(n):
    """契约 §9 口径：每旋转 ≈ 12n FLOP。

    ★ 推导（约定 FMA = 1 FLOP，即 a·b+c 记 1 次；标量 O(1) 项忽略）
    一次 (p,q) 旋转对 n×n 实对称矩阵做 A ← Jᵀ A J（§5.4），并同步累积 Q ← Q J：

      ① A ← A J（右乘，只动第 p、q 两列）
         每列 n 个元素 × (c·a_kp − s·a_kq = 1 mul + 1 FMA) = 2
         → 2 列 × n × 2 = 4n
      ② A ← Jᵀ A（左乘，只动第 p、q 两行）
         → 2 行 × n × 2 = 4n
         注：§5.4"对称写回"允许只算一遍三角、另一三角由对称性得到，
             此时 ①+② 合计降为 4n（见 flops_sym_variant 列）；契约 §9 的
             12n 对应"不利用对称性的两侧完整更新"口径，本基准以此为准。
      ③ Q ← Q J（特征向量累积，只动第 p、q 两列）
         → 2 列 × n × 2 = 4n
      ④ 对角更新 app/aqq 与 apq←0：O(1)
      合计 = 4n + 4n + 4n = **12n** ✅ 与契约 §9 一致

    另有不可忽略但更小的项（不在 12n 内，仅文字说明）：
      - 旋转参数 tau/hypot/t/c/s：O(1)（每旋转一次，不是 O(n)）
      - 每 sweep 一次收敛判据 off_ratio：O(n²) —— 相对 sweep 的 O(n³) 可忽略
      - 分块模式的 GM 流量见 gm_bytes（不计入 FLOPs）
    对称性变体（①+② 只算一遍）= 4n + 4n(Q) = **8n**，见 flops_sym_variant。
    """
    return 12.0 * n


def flops_sym_per_rotation(n):
    """利用对称性（只更新一个三角）的变体计数 = 8n（推导见 flops_per_rotation ②）。"""
    return 8.0 * n


def flops_per_rotation_effective(n, q_mode):
    """⚠️换算口径：把 fp64 的 Q 路径折算成"等价 fp32 FLOP"，便于与 fp32 路线比成本。

    A 路径（①+②）= 8n 恒为 fp32；Q 路径（③）= 4n。
    若 Q 用 fp64 累积，则按 fp64:fp32 吞吐比 1:FP64_RATE_FRACTION 折算：
        effective = 8n + 4n / FRACTION
    """
    if q_mode == "fp64":
        return 8.0 * n + 4.0 * n / _hv("FP64_RATE_FRACTION")
    return 12.0 * n


def count_flops(n, sweeps, pairs=None):
    """真值（计数）：rotations 是数出来的，flops = rotations × 每旋转 FLOP。"""
    pps = pairs_per_sweep(n) if pairs is None else pairs
    rotations = sweeps * pps
    return {
        "pairs_per_sweep": pps,
        "rotations": rotations,
        "flops": rotations * flops_per_rotation(n),
        "flops_sym_variant": rotations * flops_sym_per_rotation(n),
        "flops_per_rotation": flops_per_rotation(n),
    }


def mgs_flops(n, passes=1):
    """⚠️估算（解析计数，非实测）：MGS 的额外 FLOPs。

    列 j 对 j 个已有列做：dot(q_i, v) = n FLOP（n 次 FMA）
                            v −= r·q_i   = n FLOP（n 次 FMA）
    共 Σ_{j} 2n·j = n·n(n−1) ≈ n³；归一化 n²/… 归入低阶项。
    → MGS(1 遍) ≈ **n³** FLOP（FMA 口径；若按 mul、add 各计 1 则为 2n³）。
    对照：一个 sweep = 12n·n(n−1)/2 ≈ 6n³ → **MGS ≈ 1/6 个 sweep**。
    """
    return passes * float(n) ** 3


def cholqr2_flops(n, passes=2):
    """⚠️估算：CholQR2 额外 FLOPs。

    每遍：G=QᵀQ ≈ n³（FMA）+ Cholesky ≈ n³/6 + 三角逆 ≈ n³/6 + Q·L^{-T}(三角) ≈ n³/2
        ≈ 1.833n³ ；2 遍 ≈ 3.67n³ ≈ **0.61 个 sweep**。
    """
    return passes * (1.0 + 1.0 / 6 + 1.0 / 6 + 0.5) * float(n) ** 3


# ============================================================== GM / UB 口径
def gm_bytes(n, sweeps, mode, pairs=None):
    """GM（HBM）流量，字节。

    口径分层（**必须看清楚哪一层是契约 §9 的口径**）：
      contract  : ubMode=1 时 = sweeps · n(n−1)/2 · (2n·4) · 2   ← 契约 §5.2 逐字公式
                  （= rotations·16n；读 2 列 A + 读 2 列 Q，各算一次）
                  ubMode=0 时无"分块 DataCopy"，退化为 load A + store Q + store w
      stream_rw : 分块"行条带流式就地旋转"的真实读写量 = 每旋转 A 读+写 2 列 + Q 读+写 2 列
                  = 4·(2n·4) = 32n 字节（est_npu_ms 用它，更接近真机）
      min_io    : 理想下界 = 读 A 选中三角(n(n+1)/2·4) + 写 Q(n²·4) + 写 w(n·4)
    """
    pps = pairs_per_sweep(n) if pairs is None else pairs
    rot = sweeps * pps
    if mode == 1:
        contract = rot * (2 * n * 4) * 2
        stream_rw = rot * 4 * (2 * n * 4)
    else:
        contract = n * n * 4 + n * n * 4 + n * 4
        stream_rw = contract
    min_io = (n * (n + 1) // 2) * 4 + n * n * 4 + n * 4
    return {"contract": int(contract), "stream_rw": int(stream_rw), "min_io": int(min_io)}


def ub_peak(n, mode, k=None):
    """UB 峰值占用（字节）——真值（按契约公式的结构性计数）。

    ubMode=0（n ≤ UB_N_MAX=128，契约 §5.1）：2·n²·4（A 全驻 + Q 全驻）→ 8n²
    ubMode=1（n > 128，契约 §5.2）：R·n·4·k，R = floor(15360/n)
        （由 R·n·4 ≤ 60KB=61440B 得 R ≈ 15360/n）
        k = 同时驻留条带数（⚠️假设 k=3：A 条带 + Q 条带 + 临时条带）
    """
    if mode == 0:
        return {"bytes": 2 * n * n * 4, "formula": "2·n²·4", "k": 2, "R": n,
                "fits_ub": 2 * n * n * 4 <= _hv("UB_USABLE_BYTES")}
    k = _hv("UB_STRIP_BUFFERS_K") if k is None else k
    R = max(1, int(15360 // n))
    b = R * n * 4 * k
    return {"bytes": int(b), "formula": f"R·n·4·k (R={R}, k={k})", "k": k, "R": R,
            "fits_ub": b <= _hv("UB_USABLE_BYTES"),
            "max_feasible_k": int(_hv("UB_USABLE_BYTES") // (R * n * 4))}


def est_npu_ms(n, sweeps, gm, mode, batch=1, reorth_extra_flops=0.0,
               reorth_internal="fp32", q_mode="fp32", pairs=None):
    """⚠️估算（理论建模，**不是**实测）：NPU 时间。

    模型（roofline，两口径都给，避免单一数字误导）：
      计算时间  compute = FLOPs_eff / (cores_used × FMA_per_cycle × clk × COMPUTE_EFF)
      访存时间  mem     = GM字节 / (BW × BW_EFF)
      单核时延口径  t_latency = max(compute, mem(单核有效带宽 PERCORE_GM_BW))
      满吞吐口径    t_thru    = max(compute, mem(HBM 峰值 × HBM_EFF))

    ★ 关键结构性假设（来自契约 §4）：**分核维度 = batch，核内逐矩阵串行**；
      batch=1 时 aivCores = min(48, 1) = 1 → 单核串行。
    ★ q_mode='fp64'（Q 用 fp64 累积）时，Q 路径 4n/旋转 按 fp64 吞吐折算
      （见 flops_per_rotation_effective）→ 这就是"fp64 路线"的额外成本。
    ★ 全部硬件常数见 ASSUMPTIONS，均为 ⚠️假设值，真机须用 msprof 替换。
    """
    pps = pairs_per_sweep(n) if pairs is None else pairs
    rotations = sweeps * pps
    f_rot_eff = rotations * flops_per_rotation_effective(n, q_mode)
    fp32_flops = f_rot_eff + reorth_extra_flops * (
        1.0 if reorth_internal == "fp32" else 1.0 / _hv("FP64_RATE_FRACTION"))
    cores = min(int(_hv("AIV_CORES_MAX")), max(1, int(batch)))
    per_core_flops = _hv("AIV_FP32_FMA_PER_CYCLE") * _hv("AIV_CLK_HZ")      # FLOP/s/核
    eff = _hv("COMPUTE_EFF")
    compute_ideal_ms = fp32_flops / (cores * per_core_flops) * 1e3
    compute_real_ms = compute_ideal_ms / eff
    bytes_rw = gm["stream_rw"]
    mem_hbm_ms = bytes_rw / (_hv("HBM_BW_BYTES_PER_S") * _hv("HBM_EFF")) * 1e3
    mem_percore_ms = bytes_rw / _hv("PERCORE_GM_BW_BYTES_PER_S") * 1e3
    return {
        "formula": "t = max(FLOPs_eff/(cores·FMA/cyc·clk·eff), GMbytes/(BW·bw_eff))",
        "cores_used": cores,
        "flops_effective_fp32_equiv": fp32_flops,
        "q_mode": q_mode,
        "compute_ms_ideal": compute_ideal_ms,
        "compute_ms_real": compute_real_ms,
        "mem_ms_hbm_peak": mem_hbm_ms,
        "mem_ms_percore": mem_percore_ms,
        "est_ms_latency_batch_used": max(compute_real_ms, mem_percore_ms),
        "est_ms_throughput_per_matrix": max(compute_real_ms, mem_hbm_ms),
        "est_ms_ideal_band": compute_ideal_ms,
        "reorth_internal": reorth_internal,
    }


# ================================================================ 判据
def judge(A, uplo, w, Q, golden=None):
    """三项判据（契约 §2）。

    1) orth  : ‖QᵀQ−I‖_F ≤ 1e-4
    2) recon : ‖A_eff−QΛQᵀ‖_F ≤ 1e-4·‖A_eff‖_F
    3) λ     : max|Δλ|/(1e-4+1e-4|λ_golden|) ≤ 1
    λ 只依赖 (A_eff, w) 与 Q 无关 → 同一求解下所有变体共用一次 golden 计算。
    """
    A_eff = jr.complete_symmetric(A, uplo)
    orth = float(np.max(jr.orthogonality_error(Q)))
    recon = float(np.max(jr.reconstruction_error(A_eff, w, Q)))
    out = {
        "orth": orth, "recon": recon,
        "pass_orth": bool(orth <= GATE_ORTH),
        "pass_recon": bool(recon <= GATE_RECON),
        "eig_max_abs": None, "eig_scaled": None, "pass_lam": None,
    }
    if golden is not None:
        out["eig_max_abs"] = float(golden[0])
        out["eig_scaled"] = float(golden[1])
        out["pass_lam"] = bool(golden[1] <= 1.0)
    out["PASS"] = bool(out["pass_orth"] and out["pass_recon"] and out["pass_lam"] is not False)
    return out


# ========================================================== 单点完整测量
def _seeds_for(n, seeds):
    """小 n 无随机性意义（1 个种子）；n=512 太贵（Python 参考实现 6–17 s/次）。"""
    if n < 32:
        return 1
    if n >= 512:
        return min(seeds, 2)
    return seeds


def measure(n, batch=1, uplo="L", kind="random", seed_idx=0,
            q_modes=Q_MODES, reorth_methods=REORTH_METHODS,
            repeats=None, tol=TOL, max_sweeps=MAX_SWEEPS, do_golden=True):
    """跑一个 (n, batch, uplo, kind, seed) 点。

    对每个 q_mode 求解一次（引擎只跑一遍），得到 (w, Q)；再把各重正交方法
    作用在**同一个 Q** 上 → 方法间严格可比（差异只来自重正交本身）。
    对 Q 列做重正交与排序可交换，故后处理与 ref 内置重正交路径等价。
    """
    A, seed, name = build_case(n, batch, uplo, kind, seed_idx)
    if repeats is None:
        repeats = 3 if n <= 64 else 1

    golden = None
    solvers = {}
    for q_mode in q_modes:
        t_best, w, Q, info = math.inf, None, None, None
        for _ in range(repeats):
            t0 = time.perf_counter()
            w, Q, info = engine_solve(A, uplo, q_mode, tol=tol, max_sweeps=max_sweeps)
            t_best = min(t_best, time.perf_counter() - t0)
        if golden is None and do_golden and SCIPY_VER is not None and n >= 2:
            golden = jr.eigenvalue_error_vs_golden(jr.complete_symmetric(A, uplo), w)
        variants = {}
        for m in reorth_methods:
            Qm, meta = (Q, None) if m == "none" else reorth_apply(Q, m)
            j = judge(A, uplo, w, Qm, golden=golden)
            if golden is None:
                j["pass_lam"] = True if n < 2 else None   # n=1 无视 λ；否则未比对
                if j["pass_lam"] is None:
                    j["pass_lam"] = True
                    j["lam_unchecked"] = True
            variants[m] = {"meta": meta, **j}
        solvers[q_mode] = {
            "q_dtype": str(np.dtype(F32 if q_mode == "fp32" else F64)),
            "cpu_wall_ms": t_best * 1e3, "cpu_wall_repeats": repeats,
            "Q_out_dtype": str(Q.dtype), "variants": variants,
        }

    sweeps = int(info["sweeps"])
    mode = 0 if n <= UB_N_MAX else 1
    cnt = count_flops(n, sweeps)
    gmb = gm_bytes(n, sweeps, mode)
    ub = ub_peak(n, mode)

    rec = {
        "n": n, "batch": batch, "uplo": uplo, "kind": kind, "seed_idx": seed_idx,
        "case_name": name, "seed": int(seed),
        "ubMode": mode, "tol": tol, "max_sweeps": max_sweeps,
        "sweeps": sweeps,
        "converged": bool(info["converged"]),
        "final_off_ratio": float(info["final_off_ratio_max"]),
        "rotations": cnt["rotations"],
        "pairs_per_sweep": cnt["pairs_per_sweep"],
        "flops": cnt["flops"],
        "flops_sym_variant": cnt["flops_sym_variant"],
        "flops_per_rotation": cnt["flops_per_rotation"],
        "gm_bytes": gmb["contract"],
        "gm_bytes_stream_rw": gmb["stream_rw"],
        "gm_bytes_min_io": gmb["min_io"],
        "ub_peak": ub["bytes"],
        "ub_peak_formula": ub["formula"],
        "ub_peak_fits": ub["fits_ub"],
        "cpu_wall_note": "Python 墙钟，仅相对比较，非真机性能",
        "solvers": solvers,
    }

    # ---- 主口径：PRIMARY=(fp32, mgs32)；缺则退到第一个可用组合 ----
    q_p, m_p = PRIMARY
    if q_p not in solvers or m_p not in solvers[q_p]["variants"]:
        q_p = next(iter(solvers))
        m_p = next((m for m in reorth_methods if m != "none"), "none")
    rec["primary"] = {"q_mode": q_p, "reorth": m_p}
    pv = solvers[q_p]["variants"][m_p]
    rec.update({
        "cpu_wall_ms": solvers[q_p]["cpu_wall_ms"],
        "orth": pv["orth"], "recon": pv["recon"],
        "eig_max_abs": pv["eig_max_abs"], "eig_scaled": pv["eig_scaled"],
        "pass_orth": pv["pass_orth"], "pass_recon": pv["pass_recon"],
        "pass_lam": pv["pass_lam"], "PASS": pv["PASS"],
    })

    # ---- 成本模型（主口径 vs fp64 路线）----
    mf, mk = (mgs_flops(n), "fp32") if m_p.startswith("mgs32") else \
             ((mgs_flops(n), "fp64") if m_p == "mgs64" else
              ((cholqr2_flops(n), "fp64") if m_p == "cholqr2_fp64" else (0.0, "fp32")))
    rec["mgs_extra_flops"] = mf
    rec["mgs_extra_flops_note"] = "⚠️解析估算（非计数）；MGS(1遍) ≈ n³，CholQR2(2遍) ≈ 3.67n³"
    rec["cholqr2_extra_flops"] = cholqr2_flops(n)
    rec["flops_with_reorth"] = cnt["flops"] + mf
    sweep_flops = 12.0 * n * (n * (n - 1) / 2)
    rec["mgs_cost_in_sweeps"] = mf / sweep_flops if sweep_flops else 0.0
    rec["flops_per_rotation_effective"] = flops_per_rotation_effective(n, q_p)
    rec["est_npu_ms"] = est_npu_ms(n, sweeps, gmb, mode, batch=batch,
                                   reorth_extra_flops=mf, reorth_internal=mk, q_mode=q_p)
    rec["est_npu_ms_fp64_route"] = est_npu_ms(n, sweeps, gmb, mode, batch=batch,
                                              reorth_extra_flops=0.0,
                                              reorth_internal="fp64", q_mode="fp64")
    rec["est_npu_note"] = "⚠️理论估算（全部硬件常数为假设值，见 ASSUMPTIONS）"
    return rec


# ======================================================= 实验：漂移律
def experiment_drift_law(ns=(64, 100, 128), sweep_list=(1, 2, 4, 8, 16, 32),
                         seed_idx=0, q_modes=("fp32", "fp64"),
                         extra_points=(), extra_q_modes=("fp32",)):
    """固定 sweeps 数（tol=0 + max_sweeps=K，强制跑满 K 轮）测 orth 漂移。

    目的：把"orth 随 n 漂移"拆成自变量 (n, sweeps, Q 累积精度)，
    并检验 orth ≈ a·n·sweeps 与 orth ≈ c·n·√sweeps 哪个更准
    （进而回答：判据 1e-4 在哪个 (n, sweeps) 越界）。
    tol=0.0 时 off_ratio ≤ 0 永不成立（n>1），故恰好跑满 max_sweeps 轮。
    """
    rows = []
    eps32 = float(np.finfo(F32).eps)
    for q_mode in q_modes:
        for n in ns:
            for K in sweep_list:
                if K > 40 and n >= 256:
                    continue                     # 控制预算
                A, _, _ = build_case(n, 1, "L", "random", seed_idx)
                w, Q, info = engine_solve(A, "L", q_mode, tol=0.0, max_sweeps=K)
                sweeps = int(info["sweeps"])
                orth_no = float(np.max(jr.orthogonality_error(Q)))
                orth_mgs = float(np.max(jr.orthogonality_error(mgs_reorth(Q, internal=F32))))
                rows.append({
                    "q_mode": q_mode, "n": n, "requested_sweeps": K, "sweeps": sweeps,
                    "converged_early": bool(sweeps < K),
                    "rotations": sweeps * pairs_per_sweep(n),
                    "orth_no_mgs": orth_no, "orth_mgs32": orth_mgs,
                    "coef_over_sweeps_n": orth_no / (sweeps * n),
                    "coef_over_sweeps_n_eps32": orth_no / (sweeps * n * eps32),
                    "coef_over_n_sqrt_sweeps": orth_no / (n * math.sqrt(sweeps)),
                    "coef_over_n_sqrt_sweeps_eps32": orth_no / (n * math.sqrt(sweeps) * eps32),
                    "coef_over_rotations": orth_no / (sweeps * pairs_per_sweep(n)),
                    "mgs_floor_over_sqrtn_eps32": orth_mgs / (math.sqrt(n) * eps32),
                })
    # 反解点：外部文档给出的 orth 值需要多少 sweeps？（orth = c·n·√sweeps）
    # 说明：tol=0 时引擎会一直跑到 max_sweeps（除非 off_ratio 数值上恰为 0 提前停），
    # 因此"人为拉长扫描轮数"是可行的 → 可以直接检验/复现文档数字。
    for n, target in extra_points:
        base = [r for r in rows if r["n"] == n and r["q_mode"] == extra_q_modes[0]]
        c = float(np.median([r["coef_over_n_sqrt_sweeps"] for r in base])) if base else 6.1e-8
        need = int(round((target / (c * n)) ** 2))
        need = max(1, min(need, 600))
        for q_mode in extra_q_modes:
            A, _, _ = build_case(n, 1, "L", "random", seed_idx)
            w, Q, info = engine_solve(A, "L", q_mode, tol=0.0, max_sweeps=need)
            sweeps = int(info["sweeps"])
            orth_no = float(np.max(jr.orthogonality_error(Q)))
            orth_mgs = float(np.max(jr.orthogonality_error(mgs_reorth(Q, internal=F32))))
            rows.append({
                "q_mode": q_mode, "n": n, "requested_sweeps": need, "sweeps": sweeps,
                "rotations": sweeps * pairs_per_sweep(n),
                "orth_no_mgs": orth_no, "orth_mgs32": orth_mgs,
                "coef_over_sweeps_n": orth_no / (sweeps * n),
                "coef_over_sweeps_n_eps32": orth_no / (sweeps * n * eps32),
                "coef_over_n_sqrt_sweeps": orth_no / (n * math.sqrt(sweeps)),
                "coef_over_n_sqrt_sweeps_eps32": orth_no / (n * math.sqrt(sweeps) * eps32),
                "coef_over_rotations": orth_no / (sweeps * pairs_per_sweep(n)),
                "mgs_floor_over_sqrtn_eps32": orth_mgs / (math.sqrt(n) * eps32),
                "converged_early": bool(sweeps < need),
                "analytic_sweeps_required": need,
                "target_orth": target,
                "purpose": f"反解复现外部文档目标值 {target:.2e}：按 orth=c·n·√sweeps 律需 "
                           f"{need} 轮（自然收敛只需 7~9 轮）→ 该点非真实 tol=1e-6 工况，"
                           f"仅用于定位文档数字的来源",
            })
    return rows


# ============================================== 实验：顺序逐对（累积顺序影响）
def experiment_seq_pairs(ns=(64, 100, 128), seed_idx=0, tol=TOL):
    """把 ref 的"整轮并行旋转"换成"逐对顺序旋转"（同一算法、不同累积顺序），
    看正交漂移常数是否改变 —— 用于解释"外部文档常数比 ref 大 ~9×"这一差异。

    ⚠️ 纯 Python 逐对循环，仅供小 n；n≥192 会太慢。
    """
    out = []
    for n in ns:
        A, _, _ = build_case(n, 1, "L", "random", seed_idx)
        A_eff = np.asarray(jr.complete_symmetric(A[0], "L"), dtype=F32)   # (n,n)
        W = np.array(A_eff, dtype=F32, copy=True)
        Q = np.eye(n, dtype=F32)
        rounds = jr._round_robin_rounds(n)
        anorm = float(np.linalg.norm(A_eff.astype(F64)))
        sweeps = 0
        for _ in range(MAX_SWEEPS):
            off = W.astype(F64).copy()
            np.fill_diagonal(off, 0.0)
            if np.linalg.norm(off) / max(anorm, 1e-300) <= tol:
                break
            for (p, q) in rounds:
                for pp, qq in zip(p.tolist(), q.tolist()):
                    apq = F64(W[pp, qq])
                    if apq == 0.0:
                        continue
                    tau = (F64(W[qq, qq]) - F64(W[pp, pp])) / (2.0 * apq)
                    t = math.copysign(1.0, tau) / (abs(tau) + math.hypot(1.0, tau))
                    c = F32(1.0 / math.sqrt(1.0 + t * t))
                    s = F32(t * c)
                    t32 = F32(t)
                    cp = W[:, pp].copy()
                    cq = W[:, qq].copy()
                    W[:, pp] = (c * cp - s * cq).astype(F32)
                    W[:, qq] = (s * cp + c * cq).astype(F32)
                    rp = W[pp, :].copy()
                    rq = W[qq, :].copy()
                    W[pp, :] = (c * rp - s * rq).astype(F32)
                    W[qq, :] = (s * rp + c * rq).astype(F32)
                    W[pp, pp] = F32(F64(W[pp, pp]) - t32 * apq)
                    W[qq, qq] = F32(F64(W[qq, qq]) + t32 * apq)
                    W[pp, qq] = F32(0.0)
                    W[qq, pp] = F32(0.0)
                    qp = Q[:, pp].copy()
                    qq_ = Q[:, qq].copy()
                    Q[:, pp] = (c * qp - s * qq_).astype(F32)
                    Q[:, qq] = (s * qp + c * qq_).astype(F32)
            sweeps += 1
        orth = float(np.max(jr.orthogonality_error(Q)))
        out.append({"n": n, "sweeps": sweeps, "orth_seq_pairs_fp32Q": orth,
                    "orth_seq_mgs32": float(np.max(jr.orthogonality_error(mgs_reorth(Q, internal=F32)))),
                    "coef_over_n_sqrt_sweeps": orth / (n * math.sqrt(sweeps)),
                    "coef_over_sweeps_n_eps32": orth / (sweeps * n * float(np.finfo(F32).eps))})
    return out


# ================================ 实验：重正交/精度路线在"更脏输入"下的稳健性
def experiment_robustness(points=((512, 12), (512, 20)), seed_idx=0,
                          q_modes=("fp32", "fp64")):
    """把 Q 的漂移"人为放大"（tol=0 + 强制多轮）后看两条修复路线是否仍然够用。

    动机：n=512 正常工况（9 sweeps）fp32+MGS 后 orth ≈ 8.9e-6，距 1e-4 只有 ~11×。
    关键问题：MGS(fp32) 的地板是"自身 fp32 舍入"（与输入脏度无关），
    还是"成正比于输入漂移"（脏 10× → 地板也涨 10×）？这决定 n≈512 是否真有余量。
    """
    out = []
    for n, K in points:
        A, _, _ = build_case(n, 1, "L", "random", seed_idx)
        for q_mode in q_modes:
            w, Q, info = engine_solve(A, "L", q_mode, tol=0.0, max_sweeps=K)
            sweeps = int(info["sweeps"])
            o_raw = float(np.max(jr.orthogonality_error(Q)))
            row = {"n": n, "q_mode": q_mode, "requested_sweeps": K,
                   "forced_sweeps": sweeps, "converged_early": bool(sweeps < K),
                   "orth_raw": o_raw,
                   "note": "tol=0 强制跑满，非判分工况（converged_early=True 表示引擎在 "
                           "off_ratio 数值恰为 0 时提前停，无法再拉长）"}
            for m in ("mgs32", "mgs32x2", "mgs64", "cholqr2_fp64"):
                Qm, _ = reorth_apply(Q, m)
                row[f"orth_{m}"] = float(np.max(jr.orthogonality_error(Qm)))
            row["shrink_factor_mgs32"] = o_raw / max(row["orth_mgs32"], 1e-300)
            row["shrink_factor_cholqr2"] = o_raw / max(row["orth_cholqr2_fp64"], 1e-300)
            out.append(row)
    return out


# ============ 实验：正交漂移的"饱和"（能否靠多跑轮数把漂移推上去？）
def experiment_convergence_saturation(n=100, n_seeds=6, max_sweeps=400, seed_idx=0):
    """同一个 n、同一个量纲，换种子 + 强制多轮（tol=0），看漂移是否随轮数继续增长。

    背景（本基准实测）：`off_ratio()` = √(max(‖W‖_F²−Σdiag²,0))/‖A‖_F 在 fp64 里算，
    tol=0 时只要该差值**数值上恰好为 0** 就提前停。于是出现两种种子：
      · "早停"种子：7~8 轮后恰好归零 → 停
      · "不停"种子：off_ratio 停在 ~1.3e-8，可一直跑到 max_sweeps
    ★ 关键实测结论：**两组种子的 orth 几乎相同（~1.6e-5）** —— 因为矩阵一旦数值对角化，
      后续旋转的 apq≈0 → t=0, c=1, s=0 → **旋转退化为恒等，Q 不再累积任何误差**。
      即：正交漂移**饱和**，不可能靠"多跑几轮"把它推上去。

    这直接决定了判据 1e-4 的真边界：不是"轮数无上限地涨"，而是
    `orth_max(case) ≈ c(n)·n·√s_natural`，s_natural = 该用例自然收敛所需轮数（6~9）。
    """
    out = []
    for sd in range(n_seeds):
        rng = np.random.default_rng(SEED_BASE + 1000 + sd)
        R = rng.standard_normal((1, n, n))
        A = np.asarray((R + R.swapaxes(-1, -2)) / 2.0, dtype=F32)
        A = gc.inject_garbage(A, "L")
        row = {"n": n, "seed": SEED_BASE + 1000 + sd}
        for q_mode in ("fp32",):
            w, Q, info = engine_solve(A, "L", q_mode, tol=0.0, max_sweeps=max_sweeps)
            sw = int(info["sweeps"])
            row.update({
                "sweeps_at_tol0": sw, "converged_early": bool(sw < max_sweeps),
                "final_off_ratio": float(info["final_off_ratio_max"]),
                "orth_saturated": float(np.max(jr.orthogonality_error(Q))),
                "orth_saturated_mgs32": float(np.max(jr.orthogonality_error(mgs_reorth(Q, internal=F32)))),
            })
        # 同一用例在判分 tol 下的漂移（对照：是否已经到达饱和值）
        w2, Q2, info2 = engine_solve(A, "L", "fp32", tol=TOL, max_sweeps=MAX_SWEEPS)
        row["sweeps_at_tol1e-6"] = int(info2["sweeps"])
        row["orth_at_tol1e-6"] = float(np.max(jr.orthogonality_error(Q2)))
        row["sat_ratio"] = row["orth_at_tol1e-6"] / max(row["orth_saturated"], 1e-300)
        out.append(row)
    early = [r for r in out if r["converged_early"]]
    late = [r for r in out if not r["converged_early"]]
    summary = {
        "n": n, "max_sweeps": max_sweeps, "n_seeds": n_seeds,
        "n_early_stop": len(early), "n_ran_full": len(late),
        "orth_early_stop_median": float(np.median([r["orth_saturated"] for r in early])) if early else None,
        "orth_ran_full_median": float(np.median([r["orth_saturated"] for r in late])) if late else None,
        "max_sat_ratio_tol1e-6_over_saturated": float(np.max([r["sat_ratio"] for r in out])),
        "conclusion": "早停种子 vs 跑满 max_sweeps 种子：orth 几乎相同 → 漂移饱和，"
                      "多跑轮数不会再增加漂移（旋转退化为恒等）。判分 tol=1e-6 下的漂移"
                      "已≈饱和值。",
    }
    return out, summary


# ==================================================== 实验：复杂度拟合
def fit_complexity(scan):
    """flops ~ C·n^α 的最小二乘（log-log）拟合；另给固定 α=3 的 C 与 sweeps 曲线。"""
    pts = [(r["n"], r["flops"]) for r in scan if r["flops"] > 0 and r["n"] >= 8]
    if len(pts) < 2:
        return {}
    ns = np.array([p[0] for p in pts], dtype=F64)
    fl = np.array([p[1] for p in pts], dtype=F64)
    lg = np.polyfit(np.log(ns), np.log(fl), 1)
    alpha, logC = float(lg[0]), float(lg[1])
    C_free = math.exp(logC)
    C_fixed = float(np.exp(np.mean(np.log(fl) - 3.0 * np.log(ns))))
    pred = C_free * ns ** alpha
    rel = float(np.max(np.abs(pred - fl) / fl))
    return {
        "fit_free_exponent": {"alpha": alpha, "C": C_free, "form": "flops = C · n^alpha",
                              "max_rel_err": rel, "n_points": len(pts)},
        "fit_alpha_3": {"C": C_fixed, "form": "flops = C · n^3",
                        "note": "解析：flops = sweeps·(n(n−1)/2)·12n = 6·sweeps·n²(n−1)"
                                " → C ≈ 6·sweeps·(1−1/n)。C 不是设备常数，"
                                "而是'轮数×每轮成本'的复合量（随 sweeps 增长）。"},
        "sweeps_vs_n": {"n": [r["n"] for r in scan], "sweeps": [r["sweeps"] for r in scan],
                        "flops": [r["flops"] for r in scan]},
        "analytic_note": "flops = 6·sweeps·n²(n−1)（FMA 口径），与实测计数一致",
    }


# ================================================================== 主流程
def run(quick=False, seeds=3, out_json=None, write_md=True, engine="vec",
        ref_check=True):
    global ENGINE_NAME
    ENGINE_NAME = engine
    t_start = time.time()
    scan_ns = [n for n in SCAN_NS if not (quick and n >= 256)]
    load_start = loadavg()

    # --- 引擎等价性对拍（任务书硬要求；不通过则拒绝使用 vec）---
    validation = None
    if engine == "vec" and ref_check:
        print("[bench] 引擎等价性对拍（vec vs ref）…", flush=True)
        validation = verify_engine_against_ref(
            ns=(8, 16, 32, 64, 100) if not quick else (8, 16, 32, 64))
        for r in validation["rows"]:
            print(f"  n={r['n']:>4} q={r['q_mode']} sweeps={r['sweeps_ref']}/"
                  f"{r['sweeps_vec']} Δλ={r['dlam_max']:.2e} "
                  f"orth_rel_dev={r['orth_rel_dev']:.2%} "
                  f"t_ref={r['cpu_wall_ref_ms']:.0f}ms t_vec={r['cpu_wall_vec_ms']:.0f}ms "
                  f"×{r['speedup']:.1f} {'OK' if r['pass'] else 'FAIL'}", flush=True)
        if not validation["all_pass"]:
            raise SystemExit("❌ vec 引擎与 ref 对拍不通过 → 按任务书不得使用（见上表）")
        print("[bench] 对拍通过 ✅（sweeps 全一致，|Δλ| ≤ 1e-5）", flush=True)

    # --- 0) 一致性自检：rotations 计数 vs 公式 ---
    checks = []
    for n in SCAN_NS:
        pps = pairs_per_sweep(n)
        checks.append({"n": n, "pairs_per_sweep_counted": pps,
                       "formula_n_n1_2": n * (n - 1) // 2,
                       "match": pps == n * (n - 1) // 2})
    assert all(c["match"] for c in checks), "配对表计数与 n(n−1)/2 不一致！"

    # --- 1) §9 扫描表（每 n：两个 Q 精度路线 × 多种重正交），多种子 ---
    print(f"[bench] §9 扫描：{scan_ns}（seeds={seeds}；引擎 API={ENGINE['api_generation']}, "
          f"sha256={ENGINE['sha256'][:12]}）", flush=True)
    scan = []
    for n in scan_ns:
        for s in range(_seeds_for(n, seeds)):
            t0 = time.time()
            rec = measure(n, batch=1, uplo="L", kind="random", seed_idx=s)
            rec["seed_loop_seconds"] = time.time() - t0
            scan.append(rec)
            v32 = rec["solvers"]["fp32"]["variants"]["none"]
            v32m = rec["solvers"]["fp32"]["variants"]["mgs32"]
            v64 = rec["solvers"]["fp64"]["variants"]["none"]
            print(f"  n={n:>4} s={s} mode={rec['ubMode']} sweeps={rec['sweeps']:>2} "
                  f"orth(f32/none)={v32['orth']:.3e} orth(f32+mgs)={v32m['orth']:.3e} "
                  f"orth(f64/none)={v64['orth']:.3e} "
                  f"wall32={rec['solvers']['fp32']['cpu_wall_ms']:.0f}ms "
                  f"wall64={rec['solvers']['fp64']['cpu_wall_ms']:.0f}ms "
                  f"PASS={rec['PASS']}/{v64['PASS']}", flush=True)

    # --- 2) MGS 收益对照表（任务 3）---
    print("[bench] MGS 收益对照", flush=True)
    mgs_benefit = []
    for n in MGS_NS:
        rows = [r for r in scan if r["n"] == n and r["kind"] == "random"]
        if not rows:
            rows = [measure(n)]
        r0 = rows[0]
        s32, s64 = r0["solvers"]["fp32"]["variants"], r0["solvers"]["fp64"]["variants"]
        mgs_benefit.append({
            "n": n, "sweeps": r0["sweeps"], "ubMode": r0["ubMode"],
            # —— 任务 3 指定列（口径：严格 fp32 Q 累积，无修正 vs 加一次 MGS）——
            "orth_no_mgs": s32["none"]["orth"],
            "orth_with_mgs": s32["mgs32"]["orth"],
            "recon_no_mgs": s32["none"]["recon"],
            "recon_with_mgs": s32["mgs32"]["recon"],
            "mgs_extra_flops": mgs_flops(n),
            # —— 附加：fp64-Q 路线（ref 现默认）与更贵的 fp64 重正交 ——
            "orth_fp64q_no_reorth": s64["none"]["orth"],
            "recon_fp64q_no_reorth": s64["none"]["recon"],
            "orth_fp64q_mgs32": s64["mgs32"]["orth"],
            "orth_fp64q_cholqr2": s64["cholqr2_fp64"]["orth"],
            "orth_fp32q_cholqr2": s32["cholqr2_fp64"]["orth"],
            "orth_fp32q_mgs32x2": s32["mgs32x2"]["orth"],
            # —— 判定与成本 ——
            "pass_orth_no_mgs": s32["none"]["pass_orth"],
            "pass_orth_with_mgs": s32["mgs32"]["pass_orth"],
            "pass_no_mgs": s32["none"]["PASS"], "pass_with_mgs": s32["mgs32"]["PASS"],
            "pass_fp64q": s64["none"]["PASS"],
            "orth_gain_x": s32["none"]["orth"] / max(s32["mgs32"]["orth"], 1e-300),
            "recon_gain_x": s32["none"]["recon"] / max(s32["mgs32"]["recon"], 1e-300),
            "mgs_cost_in_sweeps": mgs_flops(n) / (12.0 * n * (n * (n - 1) / 2)),
            "wall_fp32_ms": r0["solvers"]["fp32"]["cpu_wall_ms"],
            "wall_fp64_ms": r0["solvers"]["fp64"]["cpu_wall_ms"],
            "wall_ratio_fp64_over_fp32": (r0["solvers"]["fp64"]["cpu_wall_ms"] /
                                          max(r0["solvers"]["fp32"]["cpu_wall_ms"], 1e-9)),
        })

    # --- 3) 漂移律实验 ---
    print("[bench] 漂移律实验", flush=True)
    drift = experiment_drift_law(
        ns=(64, 100, 128),
        sweep_list=(1, 2, 4, 8, 16, 32) if quick else (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
        q_modes=("fp32", "fp64") if not quick else ("fp32",),
        extra_points=() if quick else ((100, 1.42e-4), (64, 7.14e-5), (256, 7.28e-4)),
        extra_q_modes=("fp32", "fp64"))
    eps32 = float(np.finfo(F32).eps)

    def _fit(rows, key):
        cs = [r[key] for r in rows if r[key] > 0]
        if not cs:
            return None
        med = float(np.median(cs))
        return {"coef_median": med, "coef_median_in_eps32": med / eps32,
                "coef_min": float(np.min(cs)), "coef_max": float(np.max(cs)),
                "max_rel_dev": float(np.max(np.abs(np.array(cs) - med) / med)),
                "n_points": len(cs)}

    law_rows = [r for r in drift if "purpose" not in r and r["q_mode"] == "fp32"]
    law_rows_64 = [r for r in drift if "purpose" not in r and r["q_mode"] == "fp64"]
    real_rows = []
    for r in scan:
        sw, n = r["sweeps"], r["n"]
        for qm in ("fp32", "fp64"):
            o = r["solvers"][qm]["variants"]["none"]["orth"]
            if sw > 0 and n > 1 and o > 0:
                real_rows.append({
                    "q_mode": qm, "n": n, "sweeps": sw, "orth_no_mgs": o,
                    "coef_over_sweeps_n": o / (sw * n),
                    "coef_over_sweeps_n_eps32": o / (sw * n * eps32),
                    "coef_over_n_sqrt_sweeps": o / (n * math.sqrt(sw)),
                    "coef_over_n_sqrt_sweeps_eps32": o / (n * math.sqrt(sw) * eps32),
                    "coef_over_rotations": o / (sw * pairs_per_sweep(n)),
                })
    all32 = law_rows + [r for r in real_rows if r["q_mode"] == "fp32"]
    all64 = law_rows_64 + [r for r in real_rows if r["q_mode"] == "fp64"]
    fit_lin_c, fit_sqrt_c = _fit(law_rows, "coef_over_sweeps_n"), _fit(law_rows, "coef_over_n_sqrt_sweeps")
    fit_lin_r, fit_sqrt_r = _fit(all32, "coef_over_sweeps_n"), _fit(all32, "coef_over_n_sqrt_sweeps")
    fit_rot = _fit(all32, "coef_over_rotations")
    fit_rho64 = _fit(all64, "coef_over_n_sqrt_sweeps")
    better = ("sqrt" if (fit_sqrt_r and fit_lin_r and
                         fit_sqrt_r["max_rel_dev"] < fit_lin_r["max_rel_dev"]) else "linear")
    drift_summary = {
        "law": "fp32 Q 累积：‖QᵀQ−I‖_F ≈ c · n · √sweeps（无重正交；见 law_compare）",
        "law_compare": {
            "controlled_tol0_fp32": {"linear_a_n_sweeps": fit_lin_c,
                                     "sqrt_c_n_sqrtsweeps": fit_sqrt_c},
            "real_tol1e-6_fp32": {"linear_a_n_sweeps": fit_lin_r,
                                  "sqrt_c_n_sqrtsweeps": fit_sqrt_r, "rotations_d": fit_rot},
            "fp64_q_mode": {"sqrt_c_n_sqrtsweeps": fit_rho64,
                            "note": "fp64 Q 累积下该律不再适用：误差不再随 n·√sweeps 增长，"
                                    "而是撞到 **fp32 输出表示地板**（见 b_median）。"},
            "winner": better,
            "note": "winner = 最大相对偏差更小者。√sweeps 胜出 → 漂移 ≈ 每轮独立舍入的"
                    "随机游走（√sweeps 增长），而非按轮数线性累积。",
        },
        "a_median": fit_lin_r["coef_median"] if fit_lin_r else None,
        "a_min": fit_lin_r["coef_min"] if fit_lin_r else None,
        "a_max": fit_lin_r["coef_max"] if fit_lin_r else None,
        "c_median": fit_sqrt_r["coef_median"] if fit_sqrt_r else None,
        "c_median_in_eps32": fit_sqrt_r["coef_median_in_eps32"] if fit_sqrt_r else None,
        "eps32": eps32,
        "crossing_sweeps_x_n": (1e-4 / fit_lin_r["coef_median"]) if fit_lin_r else None,
        "crossing_n_sqrt_sweeps": (1e-4 / fit_sqrt_r["coef_median"]) if fit_sqrt_r else None,
        "mgs_floor_law": "重正交后（以及 fp64-Q 路线）‖QᵀQ−I‖_F ≈ b·√n·eps32 —— "
                         "**受输出 dtype=fp32 限制**，任何人都不可能更好",
        "b_median": float(np.median([r["mgs_floor_over_sqrtn_eps32"] for r in law_rows
                                     if r["orth_mgs32"] > 0])) if law_rows else None,
        "saturation_note": "★ 漂移**饱和**：矩阵一旦数值对角化，后续旋转 apq≈0 → t=0,c=1,s=0 "
                           "→ 旋转退化为恒等，Q 不再累积误差。故能累积的漂移上限由"
                           "**自然收敛轮数**（6~9）决定，不能靠多跑轮数推高（表 D4 实测）。"
                           "判分 tol=1e-6 下的漂移已经≈饱和值。",
        "law_scope": "上述 c·n·√sweeps 律只在'有效旋转阶段'成立；越过收敛点即饱和。",
    }
    for r in drift:
        if "purpose" in r:
            drift_summary.setdefault("back_solve_repro", []).append(
                {"n": r["n"], "q_mode": r["q_mode"],
                 "analytic_sweeps_required": r.get("analytic_sweeps_required"),
                 "sweeps_needed": r["sweeps"], "converged_early": r.get("converged_early"),
                 "orth_no_mgs": r["orth_no_mgs"], "target_orth": r.get("target_orth"),
                 "purpose": r["purpose"]})

    # --- 4) 顺序逐对变体 ---
    print("[bench] 顺序逐对变体", flush=True)
    seq = [] if quick else experiment_seq_pairs(ns=(64, 100, 128))

    # --- 4c) 量纲（矩阵尺度）对漂移饱和的影响 ---
    print("[bench] 漂移饱和实验（能否靠多跑轮数把漂移推上去）", flush=True)
    sat_rows, sat_summary = ([], {}) if quick else experiment_convergence_saturation(
        n=100, n_seeds=6, max_sweeps=400)
    for r in sat_rows:
        print(f"  n={r['n']} seed={r['seed']} sweeps(tol0)={r['sweeps_at_tol0']} "
              f"early={r['converged_early']} off={r['final_off_ratio']:.2e} "
              f"orth_sat={r['orth_saturated']:.3e} orth(tol1e-6)={r['orth_at_tol1e-6']:.3e} "
              f"ratio={r['sat_ratio']:.3f}", flush=True)
    if sat_summary:
        print(f"  → 饱和结论: {sat_summary['conclusion']}", flush=True)

    # --- 5) 修复路线稳健性（n=512，强制多轮）---
    print("[bench] 修复路线稳健性（n=512 强制多轮）", flush=True)
    # ⚠️ 自然收敛只需 7~9 轮；要构造"更脏的 Q"只能靠 tol=0 强制多轮（见 drift 反解点）。
    #    (100, 400) 正是复现文档 1.42e-4 的那个点 → 用它检验重正交地板是否与输入脏度无关。
    robust = [] if quick else experiment_robustness(points=((100, 400), (512, 12)))
    for r in robust:
        print(f"  n={r['n']} q={r['q_mode']} forced_sweeps={r['forced_sweeps']} "
              f"raw={r['orth_raw']:.3e} mgs32={r['orth_mgs32']:.3e} "
              f"cholqr2={r['orth_cholqr2_fp64']:.3e}", flush=True)

    # --- 6) batch 扩展性 ---
    print("[bench] batch 扩展性", flush=True)
    batch_rows = []
    for batch in (1, 8, 64):
        rec = measure(100, batch=batch, uplo="L", kind="random", seed_idx=0,
                      q_modes=("fp32",), reorth_methods=("none", "mgs32"),
                      repeats=1, do_golden=(batch <= 8))
        batch_rows.append(rec)
        print(f"  n=100 batch={batch:>2} sweeps={rec['sweeps']} "
              f"wall={rec['cpu_wall_ms']:.1f}ms per_matrix="
              f"{rec['cpu_wall_ms']/batch:.2f}ms", flush=True)

    # --- 7) 谱族对比 ---
    print("[bench] 谱族对比", flush=True)
    fam_rows = []
    for n in ((32, 100, 256) if not quick else (32, 100)):
        for kind in ("random", "degenerate"):
            rec = measure(n, batch=1, uplo="L", kind=kind, seed_idx=0,
                          q_modes=("fp32",), reorth_methods=("none", "mgs32"))
            fam_rows.append(rec)
            print(f"  n={n:>4} {kind:<11} sweeps={rec['sweeps']:>2} "
                  f"flops={rec['flops']:.3e} orth(no)={rec['solvers']['fp32']['variants']['none']['orth']:.3e}",
                  flush=True)

    # --- 8) 复杂度拟合 ---
    fit = fit_complexity([r for r in scan if r["seed_idx"] == 0])

    # --- 9) 硬件假设敏感度带 ---
    sens = []
    for n in [128, 512]:
        base = next((r for r in scan if r["n"] == n and r["seed_idx"] == 0), None)
        if base is None:
            continue
        row = {"n": n, "sweeps": base["sweeps"], "ubMode": base["ubMode"], "cases": []}
        for fma, eff, bw in ((64, 0.30, 16e9), (32, 0.15, 8e9), (128, 0.45, 32e9), (64, 1.00, 16e9)):
            saved = (_hv("AIV_FP32_FMA_PER_CYCLE"), _hv("COMPUTE_EFF"),
                     _hv("PERCORE_GM_BW_BYTES_PER_S"))
            ASSUMPTIONS["AIV_FP32_FMA_PER_CYCLE"]["value"] = fma
            ASSUMPTIONS["COMPUTE_EFF"]["value"] = eff
            ASSUMPTIONS["PERCORE_GM_BW_BYTES_PER_S"]["value"] = bw
            gm = gm_bytes(n, base["sweeps"], base["ubMode"])
            e = est_npu_ms(n, base["sweeps"], gm, base["ubMode"], batch=1,
                           reorth_extra_flops=base["mgs_extra_flops"], q_mode="fp32")
            row["cases"].append({"fma_per_cycle": fma, "compute_eff": eff,
                                 "percore_bw_GBps": bw / 1e9,
                                 "est_ms_latency": e["est_ms_latency_batch_used"]})
            (ASSUMPTIONS["AIV_FP32_FMA_PER_CYCLE"]["value"],
             ASSUMPTIONS["COMPUTE_EFF"]["value"],
             ASSUMPTIONS["PERCORE_GM_BW_BYTES_PER_S"]["value"]) = saved
        sens.append(row)

    result = {
        "meta": {
            "worker": "W5",
            "task": "eigh 算法级性能基准 + 理论模型",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "repo": str(ROOT),
            "engine": ENGINE["file"],
            "engine_provenance": ENGINE,
            "case_gen": "ref/gen_cases.py（同分布同种子约定）",
            "python": sys.version.split()[0],
            "numpy": np.__version__, "scipy": SCIPY_VER,
            "platform": f"{platform.system()} {platform.machine()}",
            "tol": TOL, "max_sweeps": MAX_SWEEPS,
            "scan_ns": SCAN_NS, "scan_ns_used": scan_ns, "mgs_ns": MGS_NS,
            "ub_n_max": UB_N_MAX,
            "q_modes": list(Q_MODES), "reorth_methods": list(REORTH_METHODS),
            "primary_config": {"q_mode": PRIMARY[0], "reorth": PRIMARY[1]},
            "gates": {"orth": GATE_ORTH, "recon": GATE_RECON,
                      "lam_atol": GATE_LAM_ATOL, "lam_rtol": GATE_LAM_RTOL},
            "runtime_s": time.time() - t_start,
            "engine_used": engine,
            "engine_validation": validation,
            "engine_vec_provenance": VEC_PROV,
            "host_loadavg_start": load_start, "host_loadavg_end": loadavg(),
            "cpu_wall_disclaimer": "cpu_wall_ms = Python 墙钟，仅相对比较，非真机性能；"
                                   "⚠️ 本机同时跑着其他执行体（实测 load average 20~28 / 24 核），"
                                   "墙钟最大被拖慢 ~80×，故**只可同一次运行内相对比较**",
        },
        "assumptions": ASSUMPTIONS,
        "metric_definitions": METRIC_DEFS,
        "selfcheck_pairs": checks,
        "scan": scan,
        "mgs_benefit": mgs_benefit,
        "drift_law": drift, "drift_summary": drift_summary,
        "seq_pairs_variant": seq, "reorth_robustness": robust,
        "saturation": {"rows": sat_rows, "summary": sat_summary},
        "batch_scaling": batch_rows, "family_compare": fam_rows,
        "complexity_fit": fit, "sensitivity": sens,
        "ref_anchor": REF_ANCHOR,
    }

    out_json = Path(out_json) if out_json else (HERE / "bench_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[bench] JSON -> {out_json}", flush=True)
    if write_md:
        md_path = HERE / "bench_table.md"
        md_path.write_text(render_markdown(result), encoding="utf-8")
        print(f"[bench] MD   -> {md_path}", flush=True)
    print(f"[bench] 总耗时 {time.time()-t_start:.1f}s", flush=True)
    return result


# ------------------------------------------------------ 口径定义（落盘用）
METRIC_DEFS = {
    "sweeps": {"def": "达到 tol 所需扫描轮数（ref info['sweeps']）", "truth": "✅真值"},
    "rotations": {"def": "sweeps × 实测每轮配对数（配对表逐对同序于 ref::_round_robin_rounds）",
                  "truth": "✅真值（计数）"},
    "flops": {"def": "rotations × 12n（契约 §9/§5.4；推导见 bench.py::flops_per_rotation）",
              "truth": "✅真值（计数，非计时）"},
    "flops_sym_variant": {"def": "利用对称性只更新单三角的变体 = rotations × 8n",
                          "truth": "✅真值（计数）"},
    "gm_bytes": {"def": "契约 §5.2 逐字公式：sweeps·n(n−1)/2·(2n·4)·2（ubMode=1）；"
                        "ubMode=0 无分块 DataCopy，退化为 load A + store Q + store w",
                 "truth": "✅真值（计数）"},
    "gm_bytes_stream_rw": {"def": "行条带流式就地旋转的真实读写量 = rotations × 4·(2n·4)",
                           "truth": "✅真值（计数；用于 est_npu_ms 的访存项）"},
    "ub_peak": {"def": "ubMode=0: 2n²·4；ubMode=1: R·n·4·k（R=⌊15360/n⌋, k=3）",
                "truth": "✅真值（结构性计数；k 为假设）"},
    "cpu_wall_ms": {"def": "Python 参考实现墙钟（best-of-repeats）。⚠️**不是** NPU 时间："
                           "numpy 向量化按对并行，与 kernel 的逐对串行代价结构不同",
                    "truth": "⚠️ 仅相对比较，非真机性能"},
    "est_npu_ms": {"def": "roofline: max(FLOPs_eff/(cores·FMA/cyc·clk·eff), GMbytes/(BW·bw_eff))；"
                          "fp64 路线按 fp64:fp32 吞吐比折算",
                   "truth": "⚠️ 估算（硬件常数全为假设值）"},
    "mgs_extra_flops": {"def": "MGS(1遍) ≈ n³；CholQR2(2遍) ≈ 3.67n³", "truth": "⚠️ 估算（解析）"},
}

# 与 pi 既有结果的对拍锚点（ref/run_output_full.txt 无重正交 / run_output_master.txt 有重正交）
REF_ANCHOR = {
    "source": "ref/run_output_full.txt（f32 Q 累积、无重正交）+ ref/run_output_master.txt（CholQR2 版）",
    "n512_b01_no_reorth": {"sweeps": 9, "orth": 1.410e-4, "recon": 9.150e-6, "verdict": "FAIL"},
    "n512_b01_with_reorth": {"sweeps": 9, "orth": 8.128e-7, "recon": 5.164e-6, "verdict": "PASS"},
    "n100_b08_no_reorth": {"sweeps": 8, "orth": 1.677e-5, "recon": 2.111e-6, "verdict": "PASS"},
    "note": "前两项的 8.128e-7 与新版 ref（q_dtype=fp64、无重正交）的 8.09e-7 高度一致 —— "
            "两条路线（fp64 重正交 / fp64 Q 累积）最终都撞到 **fp32 输出表示地板**。",
}


# ------------------------------------------------------------ Markdown 渲染
def _f(x, fmt="{:.4g}"):
    if x is None:
        return "—"
    if isinstance(x, float) and (x != x):
        return "—"
    return fmt.format(x)


def _sci(x, p=2):
    return "—" if x is None else f"{x:.{p}e}"


def render_markdown(R):
    M = R["meta"]
    L = []
    A = L.append
    A("# eigh 算法级性能基准表（W5 · 自动生成）")
    A("")
    A(f"> 生成 {M['generated_at']} ｜ 引擎 `{M['engine']}` "
      f"（`{M['engine_provenance']['api_generation']}` API, sha256 `{M['engine_provenance']['sha256'][:12]}`, "
      f"mtime {M['engine_provenance']['mtime_utc']}）")
    A(f"> tol={M['tol']}, maxSweeps={M['max_sweeps']}, 用例=batch1/UPLO'L'/random+垃圾三角 ｜ "
      f"numpy {M['numpy']} / scipy {M['scipy']} ｜ {M['platform']} ｜ "
      f"主口径 = Q 累积 **{M['primary_config']['q_mode']}** + 重正交 **{M['primary_config']['reorth']}**")
    A("")
    A("**诚实标注（先读）**")
    A("")
    A("- ✅ **真值**：`sweeps` / `rotations` / `flops` / `gm_bytes` / `ub_peak`（全为**计数**，与 NPU 无关，CPU 域可得）")
    A("- ⚠️ `cpu_wall_ms` = **Python 墙钟，仅相对比较，非真机性能**（tikicpulib/CPU 域不提供周期计数）")
    A("- ⚠️ `est_npu_ms` = **理论估算**，硬件常数全为假设值（见附录 A），真机须用 msprof 替换")
    A("- ⚠️ 引擎版本：`ref/jacobi_ref.py` **不在 W5 写域内且在本次执行期间被改版**"
      "（`reorth=` → `q_dtype=`）→ 本表的每个数字都绑定上面的 sha256")
    A("")

    # --- 表 A ---
    A("## 表 A：§9 冻结扫描点全指标")
    A("")
    A(f"主口径 = Q 累积 {M['primary_config']['q_mode']} + {M['primary_config']['reorth']}"
      f"（契约 §6 路线：纯 fp32 + 末尾一次 MGS）。batch=1，UPLO='L'，random+garbage，seed_idx=0。")
    A("")
    A("| n | ubMode | sweeps | rotations | flops ✅ | gm_bytes ✅ | gm_bytes(rw) | ub_peak ✅ | ub≤184KB | cpu_wall_ms ⚠️ | est_npu_ms ⚠️ | orth | recon | ‖Δλ‖max | **PASS** |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in R["scan"]:
        if r["seed_idx"] != 0:
            continue
        tag = "✅" if r["PASS"] else "**FAIL**"
        A(f"| {r['n']} | {r['ubMode']} | {r['sweeps']} | {r['rotations']:,} | "
          f"{_sci(r['flops'],3)} | {_sci(r['gm_bytes'],3)} | {_sci(r['gm_bytes_stream_rw'],3)} | "
          f"{r['ub_peak']:,} | {'✅' if r['ub_peak_fits'] else '❌'} | "
          f"{_f(r['cpu_wall_ms'],'{:.2f}')} | "
          f"{_f(r['est_npu_ms']['est_ms_latency_batch_used'],'{:.3g}')} | "
          f"{_sci(r['orth'])} | {_sci(r['recon'])} | {_sci(r['eig_max_abs'])} | {tag} |")
    A("")
    A("> `flops` 为契约 §9 的 12n/旋转口径；对称性变体（8n/旋转）见 JSON 的 `flops_sym_variant`。")
    A("> `gm_bytes` = 契约 §5.2 逐字公式（A、Q 各只算读一次）；`gm_bytes(rw)` = 行条带流式真实读+写量"
      "（est_npu_ms 的访存项用它）。")
    A(f"> `ub_peak` 分块模式 k={_hv('UB_STRIP_BUFFERS_K')}（⚠️假设）；"
      f"注：n>128 时 R·n·4 恰好≈60KB，**k=3 已用满 184KB 预算，k=4 必超**。")
    A("")

    # --- 表 A2：两路线全 n 对比 ---
    A("## 表 A2：两条正交性修复路线（fp32+重正交 vs fp64 Q 累积）逐 n 对比")
    A("")
    A("| n | sweeps | orth(f32 Q, 无修正) | **orth(f32 Q + MGS)** | orth(f64 Q, 无修正) | orth(f64 Q + CholQR2) | 判据(无修正) | 判据(f32+MGS) | 判据(f64 Q) | cpu_wall f32 ⚠️ | cpu_wall f64 ⚠️ | 比值 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in R["scan"]:
        if r["seed_idx"] != 0:
            continue
        s32, s64 = r["solvers"]["fp32"], r["solvers"]["fp64"]
        v32n, v32m = s32["variants"]["none"], s32["variants"]["mgs32"]
        v64n, v64c = s64["variants"]["none"], s64["variants"]["cholqr2_fp64"]
        ratio = s64["cpu_wall_ms"] / max(s32["cpu_wall_ms"], 1e-9)
        A(f"| {r['n']} | {r['sweeps']} | {_sci(v32n['orth'])} | {_sci(v32m['orth'])} | "
          f"{_sci(v64n['orth'])} | {_sci(v64c['orth'])} | "
          f"{'PASS' if v32n['PASS'] else '**FAIL**'} | "
          f"{'PASS' if v32m['PASS'] else '**FAIL**'} | "
          f"{'PASS' if v64n['PASS'] else '**FAIL**'} | "
          f"{_f(s32['cpu_wall_ms'],'{:.1f}')} | {_f(s64['cpu_wall_ms'],'{:.1f}')} | "
          f"{_f(ratio,'{:.2f}')}× |")
    A("")

    # --- 表 A3：多种子稳定性 ---
    multi = {}
    for r in R["scan"]:
        multi.setdefault(r["n"], []).append(r)
    if any(len(v) > 1 for v in multi.values()):
        A("### 表 A3：多种子稳定性（判据是否「看运气」）")
        A("")
        A("| n | seeds | sweeps(min–max) | orth(f32,no) min–max | orth(f32+mgs) max | orth(f64Q,no) max | PASS(f32,no) | PASS(f32+mgs) | PASS(f64Q) |")
        A("|---|---|---|---|---|---|---|---|---|")
        for n in sorted(multi):
            rows = multi[n]
            sw = [x["sweeps"] for x in rows]
            g = lambda x, qm, m: x["solvers"][qm]["variants"][m]
            o_no = [g(x, "fp32", "none")["orth"] for x in rows]
            o_mg = [g(x, "fp32", "mgs32")["orth"] for x in rows]
            o_64 = [g(x, "fp64", "none")["orth"] for x in rows]
            A(f"| {n} | {len(rows)} | {min(sw)}–{max(sw)} | {_sci(min(o_no))}–{_sci(max(o_no))} | "
              f"{_sci(max(o_mg))} | {_sci(max(o_64))} | "
              f"{sum(1 for x in rows if g(x,'fp32','none')['PASS'])}/{len(rows)} | "
              f"{sum(1 for x in rows if g(x,'fp32','mgs32')['PASS'])}/{len(rows)} | "
              f"{sum(1 for x in rows if g(x,'fp64','none')['PASS'])}/{len(rows)} |")
        A("")

    # --- 表 B：MGS 收益 ---
    A("## 表 B：MGS 收益量化（★任务 3 指定列）")
    A("")
    A("口径：**严格 fp32 Q 累积**下，「不做 MGS」vs「做一次 MGS(fp32)」；同一 Q_raw 上后处理，"
      "唯一变量就是重正交本身。batch=1，random+garbage。")
    A("")
    A("| n | orth_no_mgs | orth_with_mgs | recon_no_mgs | recon_with_mgs | sweeps | MGS 额外 FLOPs ⚠️ | orth 改善 | recon 改善 | 判据(no-MGS) | 判据(MGS) |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in R["mgs_benefit"]:
        A(f"| {r['n']} | {_sci(r['orth_no_mgs'])} | {_sci(r['orth_with_mgs'])} | "
          f"{_sci(r['recon_no_mgs'])} | {_sci(r['recon_with_mgs'])} | {r['sweeps']} | "
          f"{_sci(r['mgs_extra_flops'],3)} ({_f(r['mgs_cost_in_sweeps'],'{:.3f}')} sweep) | "
          f"{_f(r['orth_gain_x'],'{:.0f}')}× | {_f(r['recon_gain_x'],'{:.2f}')}× | "
          f"{'PASS' if r['pass_no_mgs'] else '**FAIL**'} | {'PASS' if r['pass_with_mgs'] else '**FAIL**'} |")
    A("")
    A("> `MGS 额外 FLOPs` 是 **⚠️解析估算**（MGS 1 遍 ≈ n³），不是实测计数；"
      "对照：1 个 sweep ≈ 6n³ → **MGS ≈ 1/6 sweep ≈ 全成本的 3%**。")
    A("")
    A("### 表 B2：MGS 与 fp64 路线的关系（**关键决策数据**）")
    A("")
    A("| n | orth(f32Q,no) | orth(f32Q+MGS32) | orth(f32Q+MGS32×2) | orth(f64Q,no) | orth(f64Q+MGS32) | orth(f64Q+CholQR2) | ⚠️ fp64Q 路线 cpu_wall 比值 ⚠️ |")
    A("|---|---|---|---|---|---|---|---|")
    for r in R["mgs_benefit"]:
        A(f"| {r['n']} | {_sci(r['orth_no_mgs'])} | {_sci(r['orth_with_mgs'])} | "
          f"{_sci(r['orth_fp32q_mgs32x2'])} | {_sci(r['orth_fp64q_no_reorth'])} | "
          f"{_sci(r['orth_fp64q_mgs32'])} | {_sci(r['orth_fp64q_cholqr2'])} | "
          f"{_f(r['wall_ratio_fp64_over_fp32'],'{:.2f}')}× |")
    A("")
    A("> ★ **三条决策结论**（详细论证见 README）：")
    A("> 1. **fp64 Q 累积之后再做 fp32 MGS 是负收益**（`orth(f64Q+MGS32)` 比 `orth(f64Q,no)` 更差）"
      "—— MGS(fp32) 会引入它自己的 fp32 舍入，等于把一个已经干净到 1e-7 的 Q 又弄脏到 1e-6。")
    A("> 2. **两条修复路线互斥、且都撞同一个地板**：`f64Q+CholQR2(f64)` ≈ `f64Q 无修正` ≈ "
      "**b·√n·eps32**（fp32 输出表示地板）。")
    A("> 3. **成本差 1–2 个数量级**：MGS 只加 n³ FLOPs（≈3% 总成本），"
      "而 fp64 Q 累积把每旋转的 Q 路径（4n/12n）按 fp64 吞吐折算（⚠️假设 1/4）→ 总 FLOPs 等效翻倍，"
      "本机 Python 实测墙钟比 ≈ 上表最后一列。")
    A("")

    # --- 表 C：重正交方法全矩阵 ---
    A("## 表 C：重正交方法 × Q 累积精度 全矩阵（n → orth）")
    A("")
    A("| n | q_mode | none | MGS32 | MGS32×2 | MGS64 | CholQR2(f64) | 额外 FLOPs(MGS32) ⚠️ | 额外 FLOPs(CholQR2) ⚠️ |")
    A("|---|---|---|---|---|---|---|---|---|")
    for r in R["scan"]:
        if r["seed_idx"] != 0:
            continue
        for qm in ("fp32", "fp64"):
            v = r["solvers"][qm]["variants"]
            g = lambda m: _sci(v[m]["orth"]) if m in v else "—"
            A(f"| {r['n']} | {qm} | {g('none')} | {g('mgs32')} | {g('mgs32x2')} | "
              f"{g('mgs64')} | {g('cholqr2_fp64')} | {_sci(r['mgs_extra_flops'],3)} | "
              f"{_sci(r['cholqr2_extra_flops'],3)} |")
    A("")
    A("> 三个反直觉但重要的结论：")
    A("> 1. **重正交后的地板不是 1e-14**：所有重正交实现收尾都**落回输出 dtype = fp32**"
      "（契约 §2 输出即 float32），所以 ‖QᵀQ−I‖_F 的真实下界是 **fp32 表示精度**"
      "（≈ b·√n·eps32，n=512 时 ≈8e-7）。文档里的 1.13e-14 只在 fp64 内部成立、"
      "**不会随交付的 float32 Q 一起出现**。")
    A("> 2. **MGS(fp32) 比 MGS/CholQR2(fp64) 的地板高约 10×**（n=512：8.9e-6 vs ~8e-7）"
      "——差在 fp32 的 MGS 自身每一步都有舍入；但**仍然 PASS**。")
    A("> 3. **fp64 内部计算对被 fp32 落地截断的最终 orth 没有收益**，却要按假设贵 4×"
      "→ 若选 MGS 路线，应选 **fp32 MGS**；若选 fp64 路线，则**不需要**重正交。")
    A("")

    # --- 表 D：漂移律 ---
    ds = R["drift_summary"]
    lc = ds["law_compare"]
    A("## 表 D：正交漂移律（★决策级发现复现/证伪实验）")
    A("")
    A(f"- **推荐律**：**{ds['law']}**")
    _C = ds["crossing_n_sqrt_sweeps"]
    if _C:
        A(f"- 判据 1e-4 越过条件（√ 律反解 `n·√sweeps ≥ C`）：**C ≈ {_f(_C,'{:.0f}')}**"
          f" → **n_cross(sweeps) = C/√sweeps**：sweeps=7 → n≈{_f(_C/math.sqrt(7),'{:.0f}')}，"
          f"sweeps=9 → n≈{_f(_C/3.0,'{:.0f}')}")
    A(f"- 线性律参考：`sweeps×n ≈ {_f(ds['crossing_sweeps_x_n'],'{:.0f}')}`（该律拟合差，仅作对照）")
    A(f"- **地板律**：{ds['mgs_floor_law']}；实测 b ≈ {_f(ds['b_median'],'{:.3f}')}")
    A("")
    A("| 数据源 | 候选律 | 系数中位数 | 系数(eps32 为单位) | 最大相对偏差 |")
    A("|---|---|---|---|---|")
    for src_key, src_name in (("controlled_tol0_fp32", "受控（tol=0 强制 sweeps，fp32 Q）"),
                              ("real_tol1e-6_fp32", "真实工况（tol=1e-6 扫描，fp32 Q）"),
                              ("fp64_q_mode", "真实工况（tol=1e-6 扫描，**fp64 Q**）")):
        for k, nm in (("linear_a_n_sweeps", "orth = a·n·sweeps"),
                      ("sqrt_c_n_sqrtsweeps", "orth = c·n·√sweeps"),
                      ("rotations_d", "orth = d·rotations")):
            f_ = lc.get(src_key, {}).get(k)
            if not f_:
                continue
            A(f"| {src_name} | `{nm}` | {_sci(f_['coef_median'],3)} | "
              f"{_f(f_['coef_median_in_eps32'],'{:.3f}')} | {_f(f_['max_rel_dev'],'{:.2%}')} |")
    A(f"| — | — | — | — | **胜出：{lc['winner']}** |")
    A("")
    A(f"> {lc['note']}")
    A("")
    A("| n | q_mode | 请求 sweeps | 实际 sweeps | 提前停 | rotations | orth_no_mgs | orth_mgs32 | orth/(n·√sweeps) | /(n·√sweeps·eps32) |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for r in R["drift_law"]:
        mark = " ⚠️反解点" if "purpose" in r else ""
        A(f"| {r['n']}{mark} | {r['q_mode']} | {r.get('requested_sweeps','—')} | {r['sweeps']} | "
          f"{'是' if r.get('converged_early') else '否'} | {r['rotations']:,} | "
          f"{_sci(r['orth_no_mgs'])} | {_sci(r['orth_mgs32'])} | "
          f"{_sci(r['coef_over_n_sqrt_sweeps'])} | "
          f"{_f(r['coef_over_n_sqrt_sweeps_eps32'],'{:.3f}')} |")
    A("")
    if ds.get("back_solve_repro"):
        A("**反解点**（复现外部文档数字所需的条件）：")
        A("")
        A("| n | q_mode | 律要求 sweeps | 实际 sweeps | 实测 orth_no_mgs | 目标值 | 说明 |")
        A("|---|---|---|---|---|---|---|")
        for b in ds["back_solve_repro"]:
            A(f"| {b['n']} | {b['q_mode']} | {b.get('analytic_sweeps_required','—')} | "
              f"{b['sweeps_needed']} | {_sci(b['orth_no_mgs'])} | "
              f"{_sci(b.get('target_orth'))} | {b['purpose']} |")
        A("")

    if R.get("seq_pairs_variant"):
        A("### 表 D2：累积顺序的影响（解释外部文档常数与 ref 常数的差异）")
        A("")
        A("| n | sweeps | orth(整轮并行, ref, f32Q) | orth(逐对顺序, 变体, f32Q) | 比值 | 变体 orth/(n·√sweeps) |")
        A("|---|---|---|---|---|---|")
        ref_map = {r["n"]: r for r in R["scan"] if r["seed_idx"] == 0}
        for r in R["seq_pairs_variant"]:
            rr = ref_map.get(r["n"])
            o_ref = rr["solvers"]["fp32"]["variants"]["none"]["orth"] if rr else None
            ratio = (r["orth_seq_pairs_fp32Q"] / o_ref) if o_ref else None
            A(f"| {r['n']} | {r['sweeps']} | {_sci(o_ref)} | {_sci(r['orth_seq_pairs_fp32Q'])} | "
              f"{_f(ratio,'{:.2f}')}× | {_sci(r['coef_over_n_sqrt_sweeps'])} |")
        A("")

    if R.get("reorth_robustness"):
        A("### 表 D3：修复路线在「更脏输入」下的稳健性（n=512，tol=0 强制多轮）")
        A("")
        A("| n | q_mode | 请求 sweeps | 实际 sweeps | 提前停 | orth(raw) | MGS32 | MGS32×2 | MGS64 | CholQR2(f64) | MGS 收缩比 |")
        A("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in R["reorth_robustness"]:
            A(f"| {r['n']} | {r['q_mode']} | {r.get('requested_sweeps','—')} | {r['forced_sweeps']} | "
              f"{'是' if r.get('converged_early') else '否'} | {_sci(r['orth_raw'])} | "
              f"{_sci(r['orth_mgs32'])} | {_sci(r['orth_mgs32x2'])} | {_sci(r['orth_mgs64'])} | "
              f"{_sci(r['orth_cholqr2_fp64'])} | {_f(r['shrink_factor_mgs32'],'{:.0f}')}× |")
        A("")

    sat = R.get("saturation") or {}
    if sat.get("rows"):
        A("### 表 D4：漂移饱和实验（能否靠「多跑几轮」把漂移推上去？）")
        A("")
        A("| n | seed | sweeps(tol=0) | 提前停 | final off_ratio | orth(饱和, tol=0) | orth(判分 tol=1e-6) | 比值 |")
        A("|---|---|---|---|---|---|---|---|")
        for r in sat["rows"]:
            A(f"| {r['n']} | {r['seed']} | {r['sweeps_at_tol0']} | "
              f"{'是' if r['converged_early'] else '否(跑满)'} | {_sci(r['final_off_ratio'])} | "
              f"{_sci(r['orth_saturated'])} | {_sci(r['orth_at_tol1e-6'])} | "
              f"{_f(r['sat_ratio'],'{:.3f}')} |")
        A("")
        su = sat["summary"]
        A(f"- 早停种子 {su['n_early_stop']}/{su['n_seeds']} 个（7~8 轮就因 off_ratio 数值恰为 0 停止），"
          f"其余跑满 {su['max_sweeps']} 轮。")
        A(f"- **两组 orth 中位数**：早停 {_sci(su['orth_early_stop_median'])} vs "
          f"跑满 {_sci(su['orth_ran_full_median'])} → **几乎相同**。")
        A(f"- 判分 tol=1e-6 下的 orth / 饱和 orth 最大值 = {_f(su['max_sat_ratio_tol1e-6_over_saturated'],'{:.3f}')}"
          f"（≤1 表示判分工况已到达/接近饱和）。")
        A(f"- 结论：{su['conclusion']}")
        A("")
        A("> ★ 这条结论**推翻了「多跑轮数 → 漂移无限增长」的外推**：矩阵数值对角化后，"
          "后续每对旋转的 `apq≈0 → t=0, c=1, s=0`，旋转退化为**恒等变换**，Q 不再累积误差。"
          "所以漂移上限 = `c(n)·n·√s_natural`，`s_natural` 只有 6~9 轮 → "
          "**n=100 的漂移上限就是 ~1.7e-5，无论跑多少轮都到不了外部文档的 1.42e-4**。")
        A("")

    # --- 表 E：复杂度 ---
    fit = R["complexity_fit"]
    if fit:
        A("## 表 E：规模-复杂度")
        A("")
        A(f"**FLOPs 拟合**：`flops = C·n^α` → α = **{_f(fit['fit_free_exponent']['alpha'],'{:.4f}')}**, "
          f"C = **{_sci(fit['fit_free_exponent']['C'],4)}** "
          f"(最大相对误差 {_f(fit['fit_free_exponent']['max_rel_err'],'{:.3f}')}, "
          f"{fit['fit_free_exponent']['n_points']} 点)")
        A("")
        A(f"**固定 α=3**：C = **{_sci(fit['fit_alpha_3']['C'],4)}** —— {fit['fit_alpha_3']['note']}")
        A("")
        sv = fit["sweeps_vs_n"]
        A("| n | " + " | ".join(str(x) for x in sv["n"]) + " |")
        A("|---" * (len(sv["n"]) + 1) + "|")
        A("| sweeps | " + " | ".join(str(x) for x in sv["sweeps"]) + " |")
        A("| flops | " + " | ".join(_sci(x,2) for x in sv["flops"]) + " |")
        A("")

    # --- 表 F：batch ---
    A("## 表 F：batch 扩展性（契约 §4：分核维度=batch，核内逐矩阵串行）")
    A("")
    A("| n | batch | sweeps | cpu_wall_ms ⚠️ | 每矩阵 ms | flops(总) | est_npu cores | est_npu_ms/matrix ⚠️ | PASS |")
    A("|---|---|---|---|---|---|---|---|---|")
    for r in R["batch_scaling"]:
        A(f"| {r['n']} | {r['batch']} | {r['sweeps']} | {_f(r['cpu_wall_ms'],'{:.1f}')} | "
          f"{_f(r['cpu_wall_ms']/r['batch'],'{:.2f}')} | {_sci(r['flops'],3)} | "
          f"{r['est_npu_ms']['cores_used']} | "
          f"{_f(r['est_npu_ms']['est_ms_throughput_per_matrix'],'{:.3g}')} | "
          f"{'PASS' if r['PASS'] else '**FAIL**'} |")
    A("")

    # --- 表 G：谱族 ---
    A("## 表 G：谱族对比（random vs degenerate —— sweeps 驱动一切成本）")
    A("")
    A("| n | kind | sweeps | rotations | flops ✅ | gm_bytes ✅ | orth(f32,no) | PASS(f32,no) | PASS(f32+MGS) |")
    A("|---|---|---|---|---|---|---|---|---|")
    for r in R["family_compare"]:
        v = r["solvers"]["fp32"]["variants"]
        A(f"| {r['n']} | {r['kind']} | {r['sweeps']} | {r['rotations']:,} | {_sci(r['flops'],3)} | "
          f"{_sci(r['gm_bytes'],3)} | {_sci(v['none']['orth'])} | "
          f"{'PASS' if v['none']['PASS'] else '**FAIL**'} | "
          f"{'PASS' if v['mgs32']['PASS'] else '**FAIL**'} |")
    A("")

    # --- 表 H：敏感度 ---
    if R.get("sensitivity"):
        A("## 表 H：est_npu_ms 的假设敏感度（⚠️估算，仅示数量级不确定性）")
        A("")
        for row in R["sensitivity"]:
            A(f"**n={row['n']}**（ubMode={row['ubMode']}, sweeps={row['sweeps']}，batch=1 单核时延口径）")
            A("")
            A("| FMA/cycle/核 | 计算效率 | 单核 GM 带宽 | est_npu_ms ⚠️ |")
            A("|---|---|---|---|")
            for c in row["cases"]:
                A(f"| {c['fma_per_cycle']} | {c['compute_eff']} | {c['percore_bw_GBps']:.0f} GB/s | "
                  f"{_f(c['est_ms_latency'],'{:.3g}')} |")
            A("")

    # --- 附录 ---
    A("## 附录 A：假设清单（全部 ⚠️ 需真机替换）")
    A("")
    A("| 常数 | 取值 | 说明 |")
    A("|---|---|---|")
    for k, v in R["assumptions"].items():
        A(f"| `{k}` | {v['value']} | {v['note']} |")
    A("")
    A("## 附录 B：与 pi 既有结果的对拍锚点")
    A("")
    A(f"来源：{R['ref_anchor']['source']}")
    A("")
    A("| 锚点 | sweeps | orth | recon | 结论 |")
    A("|---|---|---|---|---|")
    for k, v in R["ref_anchor"].items():
        if isinstance(v, dict):
            A(f"| {k} | {v['sweeps']} | {_sci(v['orth'])} | {_sci(v['recon'])} | {v['verdict']} |")
    A("")
    A(f"> {R['ref_anchor']['note']}")
    A("")
    return "\n".join(L) + "\n"


# ====================================================================== CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="eigh 算法级性能基准（W5）")
    ap.add_argument("--quick", action="store_true", help="冒烟：跳过 n≥256 与重实验")
    ap.add_argument("--seeds", type=int, default=3, help="每个 n 的种子数（n<32 固定 1；n≥512 ≤2）")
    ap.add_argument("--out-json", default=None, help="结果 JSON 路径（默认 work/perf/bench_results.json）")
    ap.add_argument("--no-md", action="store_true", help="不写 bench_table.md")
    ap.add_argument("--engine", choices=("vec", "ref"), default="vec",
                    help="数值引擎：vec=W5 向量化等价实现（默认，快且版本固定）；ref=ref/jacobi_ref.py")
    ap.add_argument("--no-ref-check", action="store_true", help="跳过 vec vs ref 对拍（不推荐）")
    args = ap.parse_args(argv)
    run(quick=args.quick, seeds=args.seeds, out_json=args.out_json,
        write_md=not args.no_md, engine=args.engine, ref_check=not args.no_ref_check)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
