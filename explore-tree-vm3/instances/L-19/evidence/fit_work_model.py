#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""L-19: 平台 5 档 shape 反推 + time ~ work=m*n*batch 最小二乘拟合。
纯标准库（无 numpy），OLS 用正规方程 + 高斯消元。
数据来源：
  shape  : /home/wzh/go/cannjudge/lstsq/notes/本地数值验收-20261017.md:17-23 (5 档表, k=4 batch=1)
  time   : /home/wzh/go/cannjudge/lstsq/notes/lstsq-循环优化-下会话启动-20261017.md:56-62
           （任务书给定的每档代表值；原始逐 case best_time 见同一文档 63-80 行）
判据：
  1) 用 probe 的 time 与 work=m*n*batch 做最小二乘拟合
  2) 给 R² 与最大残差
  3) 残差 >5% 时给替代模型（含 k）
"""
import json

# (name, m, n, k, batch, time_us)
ROWS = [
    ("G1",  32,  16, 4, 1, 8.0),
    ("G2b", 128, 64, 4, 1, 23.6),
    ("G2a", 192, 96, 4, 1, 27.2),
    ("G3b", 512, 256, 4, 1, 238.0),
    ("G3a", 768, 384, 4, 1, 316.0),
]
# 逐 case 原始 best_time（同文档），用于交叉验证每档均值的稳健性
RAW_BEST = {
    "G1":  [8.29, 7.86, 8.17, 7.90],
    "G2b": [23.62, 23.51],
    "G2a": [27.20, 27.18],
    "G3b": [237.70, 239.18],
    "G3a": [315.88, 315.21],
}


def solve(A, b):
    """高斯消元（部分主元）解 A x = b。"""
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-18:
            raise ValueError("singular matrix")
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        for r in range(col + 1, n):
            f = M[r][col] / pv
            if f == 0.0:
                continue
            for c in range(col, n + 1):
                M[r][c] -= f * M[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / M[r][r]
    return x


def ols(features, y):
    """features: 每行一个样本的特征（不含常数项）；自动加常数列。返回 [t0, ...coef]。"""
    X = [[1.0] + list(f) for f in features]
    p = len(X[0])
    A = [[sum(X[i][a] * X[i][b] for i in range(len(X))) for b in range(p)] for a in range(p)]
    rhs = [sum(X[i][a] * y[i] for i in range(len(X))) for a in range(p)]
    return solve(A, rhs)


def stats(y, pred):
    n = len(y)
    ybar = sum(y) / n
    sse = sum((y[i] - pred[i]) ** 2 for i in range(n))
    sst = sum((y[i] - ybar) ** 2 for i in range(n))
    r2 = 1.0 - sse / sst if sst > 0 else float("nan")
    rel = [abs(pred[i] - y[i]) / y[i] * 100.0 for i in range(n)]
    return {
        "r2": r2,
        "rmse": (sse / n) ** 0.5,
        "max_abs_resid": max(abs(pred[i] - y[i]) for i in range(n)),
        "max_rel_resid_pct": max(rel),
        "rel_resid_pct": [round(r, 3) for r in rel],
        "pred": [round(p, 3) for p in pred],
    }


def fit_model(label, form, feat_fn, y, rows=None):
    rows = ROWS if rows is None else rows
    F = [feat_fn(m, n, k, b) for (_, m, n, k, b, _) in rows]
    try:
        beta = ols(F, y)
    except ValueError as e:
        return {"label": label, "form": form, "error": str(e)}
    pred = [beta[0] + sum(beta[i + 1] * F[j][i] for i in range(len(F[j])))
            for j in range(len(F))]
    return {"label": label, "form": form, "beta": [round(x, 12) for x in beta],
            **stats(y, pred)}


def main():
    out = {"data_source": {
        "shape": "/home/wzh/go/cannjudge/lstsq/notes/本地数值验收-20261017.md:17-23",
        "time": "/home/wzh/go/cannjudge/lstsq/notes/lstsq-循环优化-下会话启动-20261017.md:56-62",
        "note": "time 取任务书给定的每档代表值；原始逐 case best_time 用于交叉验证",
    }, "rows": []}
    W, T = [], []
    for name, m, n, k, b, t in ROWS:
        w = m * n * b
        W.append(w)
        T.append(t)
        out["rows"].append({"name": name, "m": m, "n": n, "k": k, "batch": b,
                            "work_m_n_batch": w, "time_us": t,
                            "work_ratio_vs_G1": round(w / W[0], 3),
                            "time_ratio_vs_G1": round(t / T[0], 3)})

    # 形状反推自检：表中 (m,n,k,batch) 的 work 与任务书 work 列表是否一致
    given = [512, 8.2e3, 1.88e4, 1.31e5, 2.95e5]
    out["shape_roundtrip"] = [{
        "name": r[0], "work_computed": r[1] * r[2] * r[4], "work_given": g,
        "rel_diff_pct": round((r[1] * r[2] * r[4] - g) / g * 100.0, 4),
    } for r, g in zip(ROWS, given)]
    out["shape_roundtrip_max_rel_diff_pct"] = max(
        abs(x["rel_diff_pct"]) for x in out["shape_roundtrip"])

    # ---- 判据 1/2：主模型 M1/M2（work=m*n*batch 线性） ----
    out["M1_linear_intercept"] = fit_model(
        "M1", "t = t0 + b*W", lambda m, n, k, b: [m * n * b], T)
    b2 = sum(w * t for w, t in zip(W, T)) / sum(w * w for w in W)
    pred2 = [b2 * w for w in W]
    out["M2_linear_origin"] = {"label": "M2", "form": "t = b*W", "b": b2,
                               **stats(T, pred2)}

    # ---- 判据 3：残差 >5% 时的替代模型（显式含 k） ----
    # A3a: 有效工作量幂律 t = t0 + a*(m*n*k*batch)^p（k 作为 RHS 列数缩放），扫 p
    best = None
    p = 0.05
    while p <= 1.50001:
        F = [[(m * n * k * b) ** p] for (_, m, n, k, b, _) in ROWS]
        beta = ols(F, T)
        pred = [beta[0] + beta[1] * (m * n * k * b) ** p for (_, m, n, k, b, _) in ROWS]
        st = stats(T, pred)
        if best is None or st["max_rel_resid_pct"] < best[0]:
            best = (st["max_rel_resid_pct"], p, beta, st)
        p += 0.0005
    out["A3a_power_law_with_k"] = {
        "label": "A3a", "form": "t = t0 + a*(m*n*k*batch)^p",
        "p": round(best[1], 4), "t0": best[2][0], "a": best[2][1], **best[3]}

    # A3b: 算法复杂度模型（Householder QR: O(m*n^2*batch) 分解 + O(m*n*k*batch) 应用 Q^T 到 B）
    out["A3b_qr_complexity_with_k"] = fit_model(
        "A3b", "t = t0 + a*(m*n^2*batch) + b*(m*n*k*batch)",
        lambda m, n, k, b: [m * n * n * b, m * n * k * b], T)

    # A3c: 三次 in n（含 k 的比例项），5 点/3 参数，仅作形状诊断（易过拟合）
    out["A3c_cubic_n_with_k"] = fit_model(
        "A3c", "t = t0 + a*(n*k) + b*(n^2*k) + c*(n^3*k)",
        lambda m, n, k, b: [n * k, n * n * k, n * n * n * k], T)

    # A3d: 分段线性诊断（两段：G1..G2a / G3b..G3a），仅报每段斜率
    seg = {}
    for label, idx in (("seg_small_G1_G2a", [0, 1, 2]), ("seg_large_G3b_G3a", [3, 4])):
        xs = [W[i] for i in idx]
        ys = [T[i] for i in idx]
        if len(idx) == 2:
            slope = (ys[1] - ys[0]) / (xs[1] - xs[0])
            intercept = ys[0] - slope * xs[0]
            seg[label] = {"slope_us_per_work": slope, "intercept_us": intercept}
    out["A3d_piecewise_diagnostic"] = seg

    # 交叉验证 1：用逐 case 原始 best_time 的每档均值重跑 M1
    names = [r[0] for r in ROWS]
    T2 = [sum(RAW_BEST[nm]) / len(RAW_BEST[nm]) for nm in names]
    out["M1_crosscheck_using_mean_raw_best"] = {
        "label": "M1-crosscheck", "times": [round(x, 4) for x in T2],
        **fit_model("M1", "t = t0 + b*W", lambda m, n, k, b: [m * n * b], T2)}

    # 交叉验证 2：直接用 12 个原始 case 点（每档 4/2/2/2/2 个）拟合 M1/M2
    F12 = [[m * n * b] for (nm, m, n, k, b, _t) in ROWS for _i in range(len(RAW_BEST[nm]))]
    T12 = [t for (nm, m, n, k, b, _t) in ROWS for t in RAW_BEST[nm]]
    W12 = [f[0] for f in F12]
    out["M1_on_12_raw_cases"] = {
        "label": "M1-12raw", "n_points": len(T12), "form": "t = t0 + b*W",
        **fit_model("M1", "t = t0 + b*W", lambda m, n, k, b: [m * n * b], T12,
                    rows=[r for r in ROWS for _i in range(len(RAW_BEST[r[0]]))])}
    b12 = sum(w * t for w, t in zip(W12, T12)) / sum(w * w for w in W12)
    out["M2_on_12_raw_cases"] = {
        "label": "M2-12raw", "n_points": len(T12), "form": "t = b*W", "b": b12,
        **stats(T12, [b12 * w for w in W12])}

    out["verdict_logic"] = {
        "hypothesis": "5 档 (m,n,k,batch)=表中值，work≈m*n*batch 线性模型残差 <5%",
        "shape_roundtrip_ok": out["shape_roundtrip_max_rel_diff_pct"] < 5.0,
        "shape_roundtrip_max_rel_diff_pct": out["shape_roundtrip_max_rel_diff_pct"],
        "max_rel_resid_M1_pct": out["M1_linear_intercept"]["max_rel_resid_pct"],
        "max_rel_resid_M2_pct": out["M2_linear_origin"]["max_rel_resid_pct"],
        "linear_threshold_pct": 5.0,
        "hypothesis_pass": out["M1_linear_intercept"]["max_rel_resid_pct"] < 5.0,
        "alt_models": {
            "A3a_power_law_with_k_max_rel_pct": out["A3a_power_law_with_k"]["max_rel_resid_pct"],
            "A3b_qr_complexity_with_k_max_rel_pct": out["A3b_qr_complexity_with_k"].get(
                "max_rel_resid_pct"),
            "A3c_cubic_n_with_k_max_rel_pct": out["A3c_cubic_n_with_k"].get(
                "max_rel_resid_pct"),
        },
        "k_identifiability": "5 档 k 恒为 4（无条件间变化），任何独立 k 项与常数项/规模项共线；"
                             "含 k 模型只能以 k 的形式参数给出，其系数不可由本 5 点单独辨识。",
        "k_source": "k=4 来自本地验收表（notes/本地数值验收-20261017.md:17-23），"
                    "notes/goal-card.md:44 明确『k 未单独探测』，故 k=4 是未实测假设值。",
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return out


if __name__ == "__main__":
    main()
