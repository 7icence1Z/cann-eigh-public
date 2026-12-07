# -*- coding: utf-8 -*-
"""compare.py —— 拿 kernel 输出对拍 golden（判题口径三项判据 + 两项内部诊断）。

设计原则（与 `W571_JUDGE_PROTOCOL.md` / `judge.py` 保持一致，不发明新判据）：

  三项**判题判据**（题面原文，judge.py:80-88 同式，ATOL=RTOL=1e-4）
    C1 特征值   max_i |λ_ker,i − λ_ref,i| ≤ 1e-4 + 1e-4·|λ_ref,i|      （逐元素）
    C2 正交性   ‖V_kerᵀV_ker − I‖_F ≤ 1e-4
    C3 重构     ‖A_eff − V_ker Λ_ker V_kerᵀ‖_F ≤ 1e-4·‖A_eff‖_F
  特征向量**永不逐元素比**：列整体变号是自由的（kernel 自己的约定是"每列 |v| 最大
  分量取正"，见 op_kernel/linalg_eigh.cpp:4645），简并子空间内还可任意旋转。

  两项**内部诊断**（不进判据，只用于定位）
    D1 tridiag_res = ‖T − Qᵀ A_eff Q‖_F / ‖A_eff‖_F
       · 若 kernel 额外 dump 了三对角化前端（d,e,Q），用 kernel 自己的 (T,Q) —— 这是
         真正的前端残差，能把「前端错」与「后端错」分开。
       · 若只有 (λ,V)（hostsim 标准 dump），退化为 T:=Λ_ker、Q:=V_ker 的同一条公式，
         即 ‖Λ_ker − V_kerᵀ A V_ker‖_F/‖A‖_F（kernel 的 (Λ,V) 离"精确对角化"多远）。
    D2 min_col_match   = min_j max_k |v_ker,j · v_ref,k|      （逐列、符号无关）
       min_subspace_match = min_C σ_min(V_ref,Cᵀ V_ker,C)     （按简并簇、旋转无关）
       ⚠️ 简并/紧聚类族里 min_col_match 天然 < 1，**D2 只报 WARN，不判 FAIL**。

  分级（**不接受"只有 PASS/FAIL 两档"**：fp32 下随机谱的 ‖VᵀV−I‖ 约 5e-5，
  离 1e-4 只剩 2× 余量，必须显式标出来）
    FAIL             某项实测 > 门限
    PASS_THIN_MARGIN 全过，但最紧的一项余量 < 3×（真机上随时会翻车）
    PASS_MARGIN_OK   全过且最紧的一项余量 ≥ 3×

退出码：全 PASS（含 THIN）= 0，任一 FAIL = 1，输入/格式错误 = 2。可直接挂 CI。

用法：
    py -3 compare.py --golden golden_tc02_n064_b4_u1_random.npz --kernel out.bin
    py -3 compare.py --golden g.npz --kernel out.bin --json -
"""
from __future__ import annotations

import argparse
import io
import json
import struct
import sys
from pathlib import Path

import numpy as np

import oracle_data as OD
import wy_ref

VERSION = wy_ref.ORACLE_VERSION
ATOL = wy_ref.ATOL          # 1e-4
RTOL = wy_ref.RTOL          # 1e-4
LIM_ORTH = 1e-4
LIM_REC = 1e-4
THIN = 3.0                  # 余量 < 3× 记 PASS_THIN_MARGIN

FAIL = "FAIL"
THIN_M = "PASS_THIN_MARGIN"
OK_M = "PASS_MARGIN_OK"


# --------------------------------------------------------------------- 判据
def lam_limit(lam_ref):
    """题面逐元素混合容差：1e-4 + 1e-4·|λ_ref|。"""
    return ATOL + RTOL * np.abs(lam_ref)


def _clusters(lam, deg_gap):
    """按相邻间隔把升序谱切成简并簇。簇 = 连续下标段。

    阈值的物理意义：fp32 下特征向量的可分辨下限约 `eps32·‖A‖/gap`，所以
    `gap ≲ 1e-5·max|λ|`（≈100·eps32）时该子空间内的旋转在数值上**不可判定**，
    必须按子空间比；gap 远大于它就说明单列比较是合法的。
    默认 deg_gap=1e-5 是实测标定过的（见 §5 of W571x_HOSTSIM_ORACLE.md）：
    random/laplacian 在 n≤256 上几乎不合并、tight 在 n=256 上的 2.5e-6 对会被合并。
    """
    n = lam.size
    scale = max(1.0, float(np.max(np.abs(lam), initial=0.0)))
    thr = deg_gap * scale
    groups, start = [], 0
    for i in range(1, n):
        if lam[i] - lam[i - 1] > thr:
            groups.append((start, i))
            start = i
    groups.append((start, n))
    return groups, thr


def _unit_cols(V):
    """列归一化（零列保持为 0；非单位列本身会被 C2 正交性判据抓住）。"""
    nrm = np.linalg.norm(V, axis=0)
    nrm = np.where(nrm > 0, nrm, 1.0)
    return V / nrm


def eval_slice(A_eff, lam_ref, V_ref, W_ker, V_ker,
               tri_dump=None, deg_gap=1e-5):
    """单矩阵对拍。返回全部指标 + 分级。

    tri_dump: None 或 dict(d=,e=,Q=)  —— kernel 自己 dump 的三对角化前端。
    """
    A_eff = np.asarray(A_eff, dtype=np.float64)
    n = A_eff.shape[0]
    lam_ref = np.asarray(lam_ref, dtype=np.float64)
    V_ref = np.asarray(V_ref, dtype=np.float64)
    W_ker = np.asarray(W_ker, dtype=np.float64)
    V_ker = np.asarray(V_ker, dtype=np.float64)
    na = float(np.linalg.norm(A_eff, "fro"))
    na = na if na > 0 else 1e-30

    fin = bool(np.isfinite(W_ker).all() and np.isfinite(V_ker).all())
    r = dict(n=n, finite=fin)

    if not fin:                       # NaN/Inf 一律硬失败（judge.py 的老坑，别当 0 错）
        r.update(lam_max_abs=float("nan"), lam_ratio=float("inf"), n_lam_bad=n,
                 orth=float("nan"), orth_ratio=float("inf"),
                 rec=float("nan"), rec_ratio=float("inf"),
                 tridiag_res=float("nan"), d1_source="n/a",
                 min_col_match=0.0, min_subspace_match=0.0, n_clusters=0,
                 biggest_cluster=0, worst_cluster=None,
                 worst_ratio=float("inf"), slack=0.0, grade=FAIL,
                 binding="finiteness",
                 reason="非有限输出（NaN/Inf）")
        return r

    # ---- C1 特征值
    dW = np.abs(W_ker - lam_ref)
    lim = lam_limit(lam_ref)
    n_bad = int((dW > lim).sum())
    lam_ratio = float(np.max(dW / lim, initial=0.0))

    # ---- C2 正交性
    orth = float(np.linalg.norm(V_ker.T @ V_ker - np.eye(n), "fro"))
    orth_ratio = orth / LIM_ORTH

    # ---- C3 重构
    rec = float(np.linalg.norm(A_eff - (V_ker * W_ker) @ V_ker.T, "fro") / na)
    rec_ratio = rec / LIM_REC

    # ---- D1 前端/对角化残差
    if tri_dump:
        d = np.asarray(tri_dump["d"], dtype=np.float64)
        e = np.asarray(tri_dump["e"], dtype=np.float64)
        Qk = np.asarray(tri_dump["Q"], dtype=np.float64)
        Tk = wy_ref.tridiag_matrix(d, e)
        tridiag_res = float(np.linalg.norm(Tk - Qk.T @ A_eff @ Qk, "fro") / na)
        d1_src = "kernel tridiagonalizer"
    else:
        M = V_ker.T @ A_eff @ V_ker
        tridiag_res = float(np.linalg.norm(np.diag(W_ker) - M, "fro") / na)
        d1_src = "kernel (Lambda,V) as T,Q"

    # ---- D2 列匹配 / 简并子空间匹配
    U = _unit_cols(V_ref)
    K = _unit_cols(V_ker)
    dot = np.abs(U.T @ K)                     # (k,k): dot[k, j] = |v_ref,k · v_ker,j|
    min_col = float(dot.max(axis=0).min())    # 逐 kernel 列取最佳匹配，再取最差列
    groups, clu_thr = _clusters(lam_ref, deg_gap)
    worst_sub, worst_grp = 1.0, None
    for (i0, i1) in groups:
        if i1 - i0 == 1:
            m = float(dot[i0, i0])
        else:
            s = np.linalg.svd(U[:, i0:i1].T @ K[:, i0:i1], compute_uv=False)
            m = float(s.min()) if s.size else 1.0
        if m < worst_sub:
            worst_sub, worst_grp = m, (i0, i1)
    n_clu = len(groups)
    big = max((i1 - i0) for (i0, i1) in groups)

    worst_ratio = max(lam_ratio, orth_ratio, rec_ratio)
    slack = (1.0 / worst_ratio) if worst_ratio > 0 else float("inf")
    if worst_ratio > 1.0:
        grade, reason = FAIL, _why(l_n=lam_ratio, o=orth_ratio, r=rec_ratio)
    elif slack < THIN:
        grade, reason = THIN_M, "过是过了，但余量只有 %.2f×（<3×）" % slack
    else:
        grade, reason = OK_M, "余量充足"

    r.update(lam_max_abs=float(np.max(dW, initial=0.0)), lam_ratio=lam_ratio,
             n_lam_bad=n_bad, orth=orth, orth_ratio=orth_ratio,
             rec=rec, rec_ratio=rec_ratio,
             tridiag_res=tridiag_res, d1_source=d1_src,
             min_col_match=min_col, min_subspace_match=worst_sub,
             n_clusters=n_clu, biggest_cluster=big, cluster_thr=clu_thr,
             worst_cluster=("%d..%d (k=%d)" % (worst_grp[0], worst_grp[1] - 1,
                                               worst_grp[1] - worst_grp[0])
                            if worst_grp else None),
             worst_ratio=worst_ratio, slack=slack, grade=grade, reason=reason)
    # 用 self-consistency 的方式报告"最需关注"的是哪一项
    r["binding"] = ["lambda", "orth", "recon"][
        int(np.argmax([lam_ratio, orth_ratio, rec_ratio]))]
    return r


def _why(l_n, o, r):
    bad = []
    if l_n > 1.0:
        bad.append("λ 超差(%.1f×)" % l_n)
    if o > 1.0:
        bad.append("正交超差(%.1f×)" % o)
    if r > 1.0:
        bad.append("重构超差(%.1f×)" % r)
    return "；".join(bad)


def worst_of(rows):
    """挑最差的一条（先看 grade，再看 worst_ratio）。"""
    order = {FAIL: 0, THIN_M: 1, OK_M: 2}
    return sorted(rows, key=lambda x: (order[x["grade"]], -x["worst_ratio"]))[0]


# ----------------------------------------------------------------- 读 kernel 输出
def load_kernel_npz(path):
    z = np.load(path, allow_pickle=False)
    keys = {k.lower(): k for k in z.files}
    Wk = next((keys[k] for k in ("w", "lambda", "lam", "eigenvalues", "eigvals")
               if k in keys), None)
    Vk = next((keys[k] for k in ("v", "vectors", "eigenvectors", "vecs")
               if k in keys), None)
    if Wk is None or Vk is None:
        raise ValueError("%s 缺少特征值/特征向量键（期望 W|lambda|lam、V|vectors）" % path)
    W = np.asarray(z[Wk], dtype=np.float64)
    V = np.asarray(z[Vk], dtype=np.float64)
    if V.ndim == 2:
        V = V[None]
    if W.ndim == 1:
        W = W[None]
    if V.ndim != 3 or V.shape[1] != V.shape[2] or W.shape != V.shape[:2]:
        raise ValueError("形状不合契约：W=%s V=%s" % (W.shape, V.shape))
    out = dict(W=W, V=V, extra={}, source="npz")
    # 可选的扩展 dump：kernel 自己的三对角化前端
    dk = next((keys[k] for k in ("d", "diag") if k in keys), None)
    ek = next((keys[k] for k in ("e", "offdiag") if k in keys), None)
    qk = next((keys[k] for k in ("q", "qtridiag") if k in keys), None)
    if dk and ek and qk:
        out["extra"] = dict(d=np.asarray(z[dk], np.float64),
                            e=np.asarray(z[ek], np.float64),
                            Q=np.asarray(z[qk], np.float64))
    Ak = next((keys[k] for k in ("a", "input", "echo") if k in keys), None)
    if Ak:
        A = np.asarray(z[Ak], np.float32)
        out["A"] = A[None] if A.ndim == 2 else A
    return out


def load_kernel_bin(path):
    """hostsim / host_main 的原生 dump 格式（run.py:147-157 `load_out`）：

        int32 n, int32 batch                     (8B, little-endian)
        float32 A[batch][n][n]                   行主序
        float32 W[batch][n]                      特征值（**升序**，与 ref 同序）
        float32 V[batch][n][n]                   行主序，V[i][j] = 第 j 个特征向量的第 i 个分量
                                                ⇒ 第 j **列**是特征向量 j
    """
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError("%s 太小，不是 hostsim dump" % path)
    n, batch = struct.unpack_from("<2i", raw, 0)
    if not (0 < n <= 8192 and 0 < batch <= 4096):
        raise ValueError("头部不合法 n=%d batch=%d（不是 hostsim dump？）" % (n, batch))
    nA = n * n * batch
    need = 8 + 4 * (nA + n * batch + nA)
    if len(raw) < need:
        raise ValueError("文件长度不够：%d < %d" % (len(raw), need))
    off = 8
    A = np.frombuffer(raw, "<f4", nA, off).reshape(batch, n, n)
    off += 4 * nA
    W = np.frombuffer(raw, "<f4", n * batch, off).reshape(batch, n)
    off += 4 * n * batch
    V = np.frombuffer(raw, "<f4", nA, off).reshape(batch, n, n)
    return dict(W=W.astype(np.float64), V=V.astype(np.float64),
                A=A.astype(np.float32), extra={}, source="hostsim-bin",
                trailing=len(raw) - need)


def kernel_from_golden(g):
    """`--kernel self` 用：直接把 golden 的 (λ,V) 当 kernel 输出（自洽性检查）。

    这是验收项之一 —— 若连 golden 自己都不能 PASS，说明 checker 的坐标/布局/口径
    就有问题，别拿它去判 kernel。
    """
    batch = int(g["batch"]) if np.ndim(g.get("batch", 1)) == 0 else 1
    W = np.repeat(np.asarray(g["lam"], np.float64)[None], batch, axis=0)
    V = np.repeat(np.asarray(g["V"], np.float64)[None], batch, axis=0)
    return dict(W=W, V=V, A=expand_input(g), extra={}, source="self(golden)",
                _path="self")


def load_kernel_output(path):
    p = Path(path)
    if str(path).lower() in ("self", "golden"):
        raise ValueError("'self' 需要 golden 才能展开（见 main()）")
    if not p.exists():
        raise FileNotFoundError(str(p))
    if p.suffix.lower() == ".npz":
        return load_kernel_npz(p)
    try:
        return load_kernel_bin(p)
    except Exception as e_bin:                                   # noqa: BLE001
        if p.suffix.lower() in (".npy", ".npz"):
            raise
        try:
            return load_kernel_npz(p)
        except Exception:                                        # noqa: BLE001
            raise ValueError("既不是 hostsim .bin（%s）也不是 .npz" % e_bin)


# ------------------------------------------------------------------- golden
def load_golden(path):
    z = np.load(path, allow_pickle=False)
    g = {k: z[k] for k in z.files}
    for k in ("A_eff", "lam", "V"):
        if k not in g:
            raise ValueError("%s 缺 key %s（不是 gen_golden.py 产出的 golden）" % (path, k))
    return g


def expand_input(g):
    """golden 里的 A_in 可能是 (n,n)（judge 同源，batch 片全同）或 (batch,n,n)。"""
    A_in = np.asarray(g["A_in"], dtype=np.float32)
    batch = int(g.get("batch", 1)) if np.ndim(g.get("batch", 1)) == 0 else 1
    if A_in.ndim == 2:
        return np.repeat(A_in[None], batch, axis=0)
    return A_in


# --------------------------------------------------------------------- 主流程
def compare(g, ker, lam_ref="wy", deg_gap=1e-5, lenient=False):
    """返回 (result_dict, rows)。rows 是逐 batch 的指标。"""
    A_eff = np.asarray(g["A_eff"], dtype=np.float64)
    n = A_eff.shape[0]
    ref_key = "lam" if lam_ref == "wy" else ("lam_scipy" if "lam_scipy" in g else "lam")
    lam_ref_v = np.asarray(g[ref_key], dtype=np.float64)
    V_ref = np.asarray(g["V"], dtype=np.float64)
    W, V = ker["W"], ker["V"]
    if W.shape[1] != n:
        raise ValueError("n 不一致：golden %d vs kernel %d" % (n, W.shape[1]))
    b_g = int(g["batch"]) if np.ndim(g.get("batch", 1)) == 0 else W.shape[0]
    b_k = W.shape[0]
    if b_g != b_k:
        msg = "batch 不一致：golden %d vs kernel %d" % (b_g, b_k)
        if not lenient:
            raise ValueError(msg + "（加 --lenient 可只比前 min(batch) 片）")
        b_k = min(b_g, b_k)
    if b_k != b_g:
        b_used = b_k
    else:
        b_used = b_g

    rows = []
    for k in range(b_used):
        tri = None
        if ker.get("extra"):
            ex = ker["extra"]
            d_k, e_k, Q_k = ex["d"], ex["e"], ex["Q"]
            if np.ndim(d_k) == 2:
                d_k = d_k[k]
            if np.ndim(e_k) == 2:
                e_k = e_k[k]
            if np.ndim(Q_k) == 3:
                Q_k = Q_k[k]
            tri = dict(d=d_k, e=e_k, Q=Q_k)
        try:
            row = eval_slice(A_eff, lam_ref_v, V_ref, W[k], V[k],
                             tri_dump=tri, deg_gap=deg_gap)
        except Exception as e:                                   # noqa: BLE001
            row = dict(n=n, grade=FAIL, reason="对拍抛异常: %r" % e,
                       worst_ratio=float("inf"), slack=0.0, finite=False,
                       binding="-", tridiag_res=float("nan"),
                       min_col_match=0.0, min_subspace_match=0.0,
                       lam_max_abs=float("nan"), lam_ratio=float("inf"),
                       orth=float("nan"), orth_ratio=float("inf"),
                       rec=float("nan"), rec_ratio=float("inf"), n_lam_bad=n,
                       n_clusters=0, worst_cluster=None, biggest_cluster=0,
                       cluster_thr=float("nan"))
        row["batch_index"] = k
        rows.append(row)

    worst = worst_of(rows)
    echo = None
    if ker.get("A") is not None:
        Ain = np.asarray(g["A_in"], dtype=np.float32)
        Ain0 = Ain[0] if Ain.ndim == 3 else Ain
        dmp = ker["A"][0]
        if dmp.shape == Ain0.shape:
            echo = float(np.mean(dmp.astype(np.float32) == Ain0.astype(np.float32)))
    res = dict(
        tool="compare.py", version=VERSION,
        golden=dict(path=str(g.get("_path", "?")), tc=int(g.get("tc", -1)),
                    n=n, batch=b_g, uplo=int(g.get("uplo", -1)),
                    family=str(g.get("family", "?")),
                    lam_ref=ref_key),
        kernel=dict(path=str(ker.get("_path", "?")), source=ker["source"],
                    batch=b_k),
        criteria=dict(
            lambda_eig=dict(max_abs=worst["lam_max_abs"], ratio=worst["lam_ratio"],
                            n_bad=worst["n_lam_bad"], limit="1e-4+1e-4*|lam_ref|"),
            orthogonality=dict(value=worst["orth"], ratio=worst["orth_ratio"],
                               limit=LIM_ORTH),
            reconstruction=dict(value=worst["rec"], ratio=worst["rec_ratio"],
                                limit=LIM_REC),
        ),
        diagnostics=dict(
            tridiag_res=worst["tridiag_res"], tridiag_source=worst.get("d1_source"),
            min_col_match=worst["min_col_match"],
            min_subspace_match=worst["min_subspace_match"],
            n_clusters=worst["n_clusters"], cluster_threshold=worst.get("cluster_thr"),
            biggest_cluster=worst["biggest_cluster"],
            worst_cluster=worst["worst_cluster"],
            input_echo_frac=echo,
            deg_gap=deg_gap,
        ),
        grade=worst["grade"], binding=worst["binding"], slack=worst["slack"],
        reason=worst["reason"], batch_used=b_used, batch_total=b_g,
        per_batch=[{k: v for k, v in r.items()} for r in rows],
    )
    res["exit_code"] = 0 if res["grade"] != FAIL else 1
    return res, rows


# ---------------------------------------------------------------------- 输出
def print_table(res, rows, gname, kname):
    n = res["golden"]["n"]
    print("golden : %s" % gname)
    print("         tc%02d n=%d batch=%d uplo=%s family=%s  λ 基准=%s"
          % (res["golden"]["tc"], n, res["golden"]["batch"],
             "L" if res["golden"]["uplo"] == 0 else "U",
             res["golden"]["family"], res["golden"]["lam_ref"]))
    print("kernel : %s  (%s, batch=%d)" % (kname, res["kernel"]["source"],
                                           res["kernel"]["batch"]))
    print("")
    hdr = ("%-5s %-10s %-10s %-10s %-10s %-10s %-10s %-9s %-9s %s"
           % ("batch", "lam_bad", "max|Δλ|", "λ/门限", "‖VᵀV−I‖", "正交/门限",
              "重构/‖A‖", "重构/门限", "tridiag", "分级"))
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print("%-5d %-10d %-10.2e %-10.3g %-10.2e %-10.3g %-10.2e %-9.3g %-9.2e %s"
              % (r["batch_index"], r["n_lam_bad"], r["lam_max_abs"], r["lam_ratio"],
                 r["orth"], r["orth_ratio"], r["rec"], r["rec_ratio"],
                 r["tridiag_res"], r["grade"]))
    print("-" * len(hdr))
    d = res["diagnostics"]
    print("诊断：min|列匹配|=%.3g   min|简并子空间|=%.3g   簇数=%d(最大 %d 列%s)  "
          "简并阈值 gap≤%.2e"
          % (d["min_col_match"], d["min_subspace_match"], d["n_clusters"],
             d["biggest_cluster"],
             ("，最差簇 " + d["worst_cluster"]) if d["worst_cluster"] else "",
             d["cluster_threshold"] if d.get("cluster_threshold") is not None
             else float("nan")))
    print("      tridiag_res=%.2e  [%s]" % (d["tridiag_res"], d["tridiag_source"]))
    if d["input_echo_frac"] is not None:
        print("      dump 里的 A 与 golden 输入逐元素相同比例 = %.1f%% "
              "（<100%% 属正常：kernel 常把 A 当工作区；0%% 且形状对 ⇒ 你喂错矩阵了）"
              % (100.0 * d["input_echo_frac"]))
    tag = {FAIL: "*** FAIL ***", THIN_M: "PASS（薄余量，真机有风险）",
           OK_M: "PASS"}[res["grade"]]
    print("\n判定：%s   最紧项=%s，余量 %.2f×   —— %s"
          % (tag, res["binding"], res["slack"], res["reason"]))
    if res["grade"] == THIN_M:
        print("⚠️  PASS_THIN_MARGIN：最紧项是 %s，余量只有 %.2f×。判据是**逐项相对**的"
              % (res["binding"], res["slack"]))
        print("    （λ 用 1e-4+1e-4|λ|；λ 很小时 1e-3 的绝对偏移也可能只占 0.46 倍门限），")
        print("    而真机 fp32 的舍入/规约顺序与本地不同：重根谱的 ‖VᵀV−I‖ 本来就能到")
        print("    5e-5~1e-4、紧聚类族的 λ 误差能到 1e-4 量级 ⇒ 不要把薄余量当稳过。")


def main(argv=None):
    ap = argparse.ArgumentParser(description="eigh kernel 输出 vs golden 对拍")
    ap.add_argument("--golden", required=True, help="gen_golden.py 产出的 .npz")
    ap.add_argument("--kernel", required=True, metavar="PATH|self",
                    help="kernel 输出：hostsim .bin（run.py/judge.py 产物）或 .npz；"
                         "填 self 表示拿 golden 自己当 kernel（自洽性检查）")
    ap.add_argument("--lam-ref", default="wy", choices=("wy", "scipy"),
                    help="特征值基准取 golden 的 WY 结果（默认）或 scipy 结果")
    ap.add_argument("--deg-gap", type=float, default=1e-5,
                    help="简并簇判定：相邻 λ 间隔 ≤ deg_gap·max|λ| 视为同簇（默认 1e-5）")
    ap.add_argument("--lenient", action="store_true",
                    help="batch 不一致时只比前 min(batch) 片（默认报错）")
    ap.add_argument("--json", nargs="?", const="-", default=None, metavar="PATH",
                    help="输出机器可读 JSON；'-' = stdout（此时人读表格走 stderr）")
    a = ap.parse_args(argv)

    try:
        g = load_golden(a.golden)
        g["_path"] = a.golden
        if str(a.kernel).lower() in ("self", "golden"):
            ker = kernel_from_golden(g)
        else:
            ker = load_kernel_output(a.kernel)
            ker["_path"] = a.kernel
    except Exception as e:                                       # noqa: BLE001
        print("[compare] 输入错误: %s" % e, file=sys.stderr)
        return 2

    try:
        res, rows = compare(g, ker, lam_ref=a.lam_ref, deg_gap=a.deg_gap,
                            lenient=a.lenient)
    except Exception as e:                                       # noqa: BLE001
        print("[compare] 对拍失败: %s" % e, file=sys.stderr)
        return 2

    if a.json is not None:
        txt = json.dumps(res, ensure_ascii=False, indent=2, default=float)
        if a.json == "-":
            # JSON 走 stdout、人读表格走 stderr —— 方便 `compare.py ... --json - | jq`
            buf = io.StringIO()
            import contextlib
            with contextlib.redirect_stdout(buf):
                print_table(res, rows, a.golden, a.kernel)
            print(txt)
            print(buf.getvalue(), file=sys.stderr)
            sys.stderr.flush()
        else:
            Path(a.json).write_text(txt, encoding="utf-8")
            print_table(res, rows, a.golden, a.kernel)
            print("\nJSON 已写入 %s" % a.json)
    else:
        print_table(res, rows, a.golden, a.kernel)
    return res["exit_code"]


if __name__ == "__main__":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.exit(main())
