#!/usr/bin/env python3
"""needRep/buildTab8 杠杆核查：
  (1) nosturm 回归 2x2 归因（Sturm 关 / 批量 DataCopy 关 / 两者都关）
  (2) n<=16 死表构造的开销
  (3) 判据④ cluster(gap=2.5e-4) 逐元素 V 命中率
"""
import sys, hashlib, json, os
from pathlib import Path
import numpy as np
import hs571y as HS

HERE = Path(__file__).resolve().parent
ATOL = RTOL = 1e-4
VARS = {
    "base":     HERE / "var_base",
    "nr0":      HERE / "var_nr0",
    "sturmoff": HERE / "var_sturmoff",
    "copyoff":  HERE / "var_copyoff",
    "nosturm":  Path(r"D:\cann2026\work\w646\pkgNoSturm\op_kernel"),   # 只读原件
}
EXE = {}


def exe_of(v):
    if v not in EXE:
        EXE[v] = HS.build(VARS[v], 1)
    return EXE[v]


def cluster_gap(n, seed, gap=2.5e-4, k=2, pos=None):
    """判题文档记录的数据族：Q·diag(d)·Qᵀ，d 里有一个 k 重近简并簇，对内间距 gap。"""
    rng = np.random.default_rng(seed)
    d = np.arange(n, dtype=np.float64) * (2.0 / max(n - 1, 1)) - 1.0
    p = (n // 3) if pos is None else pos
    d[p:p + k] = d[p] + gap * np.arange(k)
    Q = HS.rand_orth(n, rng)
    return (Q @ np.diag(d) @ Q.T).astype(np.float32)


def run_one(v, A, uplo=0, warm=0, reps=0, stats=False):
    vd = VARS[v]
    exp = ((vd / "linalg_eigh.cpp").as_posix(), HS.md5f(vd / "linalg_eigh.cpp"))
    return HS.run(exe_of(v), A, uplo=uplo, warm=warm, reps=reps, stats=stats, exp=exp)


def pr_sign(Ain, uplo, Vr, Vh, k=None):
    """判据④：逐列符号对齐后逐元素 isclose 命中率（全局 + 每列最小值）。"""
    U = HS.a_eff(Ain, uplo)
    w, Vref = np.linalg.eigh(U.astype(np.float64))
    Vh = np.asarray(Vh, dtype=np.float64)
    if Vh.ndim == 3:
        Vh = Vh[0]
    n = Vh.shape[0]
    Vh = Vh.reshape(n, -1)
    if k is not None:
        Vref = Vref[:, k:k + 2]
        Vh = Vh[:, k:k + 2]
    tot = 0; hit = 0; worst = 1.0
    for j in range(Vh.shape[1]):
        a = Vh[:, j]; b = Vref[:, j]
        s = 1.0 if float(np.dot(a, b)) >= 0.0 else -1.0
        ok = np.isclose(a * s, b, atol=ATOL, rtol=RTOL)
        tot += ok.size; hit += int(ok.sum())
        worst = min(worst, float(ok.mean()))
    return hit / tot, worst


def uni(s):
    """把 [HS] EST / TIMING 行解析成 dict。"""
    d = {}
    for l in s.splitlines():
        if l.startswith("[HS] EST"):
            for tok in l.split()[2:]:
                if "=" in tok:
                    k, v = tok.split("=", 1); d[k] = int(v)
        if l.startswith("[HS] TIMING"):
            for tok in l.split()[2:]:
                if tok.startswith("median_us="):
                    d["median_us"] = float(tok.split("=", 1)[1])
        if l.startswith("[HS] UBBUDGET"):
            for tok in l.split()[2:]:
                if "=" in tok:
                    k, v = tok.split("=", 1); d[k] = int(v)
    return d


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "attr"
    rows = []
    if what == "attr":
        print("%-10s %-5s %-12s %-10s %-8s %-10s" % ("var", "n", "est", "vecOps", "vecElems", "med_us"))
        for v in ("base", "sturmoff", "copyoff", "nosturm", "nr0"):
            for n in (16, 50, 64):
                A = HS.fam("random", n, 12345)
                _, _, _, err = run_one(v, A, stats=True)
                e = uni(err)
                _, _, _, err2 = run_one(v, A, warm=40, reps=120)
                t = uni(err2).get("median_us", float("nan"))
                print("%-10s %-5d %-12s %-10s %-8s %10.2f"
                      % (v, n, e.get("est"), e.get("vecOps"), e.get("vecElems"), t))
                rows.append(dict(var=v, ncell=n, **e, med_us=t))
        Path(HERE / "attr.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    elif what == "pr":
        print("%-8s %-5s %-6s %-6s %-12s %-10s %-10s" % ("var", "n", "gap", "seed", "pr_sign", "worst_col", "bitEq"))
        for v in ("base", "nr0"):
            for n in (15, 16, 50, 64):
                for seed in (12345, 7, 20261104):
                    for gap in (2.5e-4,):
                        A = cluster_gap(n, seed, gap)
                        V0 = None
                        for vv in ("base", "nr0"):
                            _, W, V, err = run_one(vv, A)
                            pr, worst = pr_sign(A, 0, W, V)
                            if vv == "base":
                                Vb, Wb = V.copy(), W.copy()
                            else:
                                same, mx = HS.bits_equal(V, Vb)
                                samew, mxw = HS.bits_equal(W, Wb)
                        print("%-8s %-5d %-6.1e %-6d %-12.6f %-10.6f %-10s"
                              % (v, n, gap, seed, pr, worst, "%s/%s" % (same, samew)))
                        rows.append(dict(var="base_vs_nr0", n=n, gap=gap, seed=seed,
                                         pr=pr, worst=worst, bitsV=same, bitsW=samew,
                                         maxdiffV=mx, maxdiffW=mxw))
        Path(HERE / "pr.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    else:
        print("modes: attr | pr")
