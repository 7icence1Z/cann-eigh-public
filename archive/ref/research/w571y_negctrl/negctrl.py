# -*- coding: utf-8 -*-
"""w571y_negctrl / negctrl.py —— N-6 负向对照 + G2（-0.0 暴露面）普查的主驱动。

三件事：
  A. 正向：var_E2ok（掩码判据 = Sm[R0] <= 0）必须与 var_base **uint32 位模式全等**，
     且三条题面判据（lam/orth/recon 占用率 <= 1、pr_sign == 1.0）通过。
  B. 负向（N-6）：var_E2n6（掩码判据换回 Lane[sXn] == 0）**必须**在这些族上报不等。
     若报通过 ⇒ 本回归没有分辨力 ⇒ 交付物失败（脚本会以 exit 1 明说）。
  C. G2：var_basec / var_E2c 的普查探针，数 Sm 里的 0x80000000。

用法：
  py -3 negctrl.py                # 全网格，结果写 results.json + results.txt
  py -3 negctrl.py --quick        # 只跑 diag/laplacian/tridiag × n=16/64 × uplo=0 × seed=12345
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nclib as N  # noqa: E402
import hs571y as HS  # noqa: E402

VARIANTS = ["var_base", "var_E2ok", "var_E2n6"]
CENSUS_VARIANTS = ["var_basec", "var_E2c"]

# ---------------------------------------------------------------- 网格定义
GRID_N = [15, 16, 50, 64]
GRID_UPLO = [0, 1]
GRID_SEED = [12345, 7, 20261104]
# 族 -> (中文名, 是否属于"必须让 N-6 报不等"的族)
FAMS = [
    ("diag",            "纯对角（含 n/8 个精确 0 ⇒ 双零退化步）",        True),
    ("laplacian",       "纯 1-D 路径 Laplacian（三对角 2/-1，无噪声）",   True),
    ("tridiag",         "一般三对角（对角 arange，次对角 1.0）",          True),
    ("lap_iso",         "Laplacian + n/8 个孤立顶点（零行零列）",         False),
    ("diag_allzero",    "全零矩阵（极端）",                              False),
    ("banded2",         "带状 w=2",                                     False),
    ("laplacian_noisy", "历史 laplacian 族（三对角 + 5%/2% 噪声）",       False),
    ("cluster",         "簇谱（gap=2.5e-4 为**簇内**间距，k=2）",          False),
    ("random",          "稠密随机对称",                                  False),
    ("neg0_in",         "稠密随机 + n*n/8 对元素**显式 -0.0**（探针灵敏度）", False),
    ("neg0_diag",       "对角阵 + n/4 个对角元**显式 -0.0**",             False),
]
QUICK_FAMS = ["diag", "laplacian", "tridiag"]


def bits_u32(x):
    return np.ascontiguousarray(np.asarray(x, dtype="<f4")).view(np.uint32)


def cell_metrics(A, uplo, W, V):
    """位模式口径 + 题面判据。"""
    d = {}
    d["W_u32"] = bits_u32(W)
    d["V_u32"] = bits_u32(V)
    d["finite"] = bool(np.all(np.isfinite(W)) and np.all(np.isfinite(V)))
    d["n_nan_W"] = int(np.isnan(np.asarray(W, np.float64)).sum())
    d["n_nan_V"] = int(np.isnan(np.asarray(V, np.float64)).sum())
    if d["finite"]:
        j = HS.judge(A, uplo, W, V)
        o = HS.occ(j)
        d["lam_occ"] = float(o["lam"])
        d["orth_occ"] = float(o["orth"])
        d["recon_occ"] = float(o["recon"])
        d["pass"] = bool(max(o["lam"], o["orth"], o["recon"]) <= 1.0)
    else:
        d["lam_occ"] = d["orth_occ"] = d["recon_occ"] = float("inf")
        d["pass"] = False
    return d


def cmp_bits(a, b):
    """返回 (完全位等?, 不同元素个数, 总元素数, 最大绝对差)。"""
    A = bits_u32(a).ravel()
    B = bits_u32(b).ravel()
    if A.shape != B.shape:
        return False, -1, -1, float("nan")
    neq = int((A != B).sum())
    d = np.abs(np.asarray(a, np.float64).ravel() - np.asarray(b, np.float64).ravel())
    mad = float(np.nanmax(d)) if d.size else 0.0
    return (neq == 0), neq, A.size, mad


_E2C_END = re.compile(r"\[E2C-END\]\s+(.*)")


def parse_census(err):
    """从 stderr 抽 [E2C-END] 汇总行（键=值 列表）。"""
    for line in err.splitlines():
        m = _E2C_END.search(line)
        if not m:
            continue
        out = {}
        for tok in m.group(1).split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                try:
                    out[k] = int(v)
                except ValueError:
                    out[k] = v
        return out
    return None


def parse_steps(err):
    """每个退化步的明细：[E2C] step ... 行。"""
    rows = []
    for line in err.splitlines():
        if not line.startswith("[E2C] step"):
            continue
        out = {}
        for tok in line.split()[2:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                try:
                    out[k] = int(v, 0) if not v.lstrip("-").isdigit() else int(v)
                except ValueError:
                    out[k] = v
        rows.append(out)
    return rows


def main(argv):
    quick = "--quick" in argv
    t0 = time.time()
    exes = {}
    blogs = {}
    for v in VARIANTS + CENSUS_VARIANTS:
        exe, log = N.build(HERE / v)
        exes[v] = exe
        blogs[v] = log
        print("[BUILD] %-11s %s  %s" % (v, exe.parent.name, N.md5f(HERE / v / "linalg_eigh.cpp")))

    ns = [16, 64] if quick else GRID_N
    uplos = [0] if quick else GRID_UPLO
    seeds = [12345] if quick else GRID_SEED
    fams = [f for f in FAMS if f[0] in QUICK_FAMS] if quick else FAMS

    cells = []
    total = len(fams) * len(ns) * len(uplos) * len(seeds)
    i = 0
    for fam, fam_cn, must_bite in fams:
        for n in ns:
            for seed in seeds:
                A = N.FAMS[fam](n, seed)
                for uplo in uplos:
                    i += 1
                    rec = dict(fam=fam, fam_cn=fam_cn, must_bite=must_bite,
                               n=n, seed=seed, uplo=uplo)
                    out = {}
                    for v in VARIANTS:
                        W, V, err = N.run(exes[v], A, uplo)
                        out[v] = cell_metrics(A, uplo, W, V)
                        out[v]["_err"] = err
                    b = out["var_base"]
                    for v in ["var_E2ok", "var_E2n6"]:
                        eq, neq, tot, mad = cmp_bits(out[v]["W_u32"], b["W_u32"])
                        rec[v + "_dW"] = dict(eq=eq, neq=neq, tot=tot, mad=mad)
                        eq2, neq2, tot2, mad2 = cmp_bits(out[v]["V_u32"], b["V_u32"])
                        rec[v + "_dV"] = dict(eq=eq2, neq=neq2, tot=tot2, mad=mad2)
                        rec[v + "_finite"] = out[v]["finite"]
                        rec[v + "_pass"] = out[v]["pass"]
                        rec[v + "_lam_occ"] = out[v]["lam_occ"]
                        rec[v + "_orth_occ"] = out[v]["orth_occ"]
                        rec[v + "_recon_occ"] = out[v]["recon_occ"]
                        rec[v + "_n_nan_W"] = out[v]["n_nan_W"]
                        rec[v + "_n_nan_V"] = out[v]["n_nan_V"]
                    rec["base_finite"] = b["finite"]
                    rec["base_pass"] = b["pass"]
                    rec["base_lam_occ"] = b["lam_occ"]
                    rec["base_orth_occ"] = b["orth_occ"]
                    rec["base_recon_occ"] = b["recon_occ"]
                    rec["base_n_nan_W"] = b["n_nan_W"]
                    rec["base_n_nan_V"] = b["n_nan_V"]
                    rec["ok_W_eq_base"] = rec["var_E2ok_dW"]["eq"]
                    rec["ok_V_eq_base"] = rec["var_E2ok_dV"]["eq"]
                    rec["n6_W_eq_base"] = rec["var_E2n6_dW"]["eq"]
                    rec["n6_V_eq_base"] = rec["var_E2n6_dV"]["eq"]
                    rec["n6_differs"] = (not rec["var_E2n6_dW"]["eq"]) or (not rec["var_E2n6_dV"]["eq"])
                    cells.append(rec)
                    print("[%3d/%3d] %-16s n=%-3d uplo=%d seed=%-9d base(pass=%d) ok(eqW=%d eqV=%d) "
                          "n6(eqW=%d eqV=%d diff=%d nanW=%d)"
                          % (i, total, fam, n, uplo, seed, int(b["pass"]),
                             int(rec["ok_W_eq_base"]), int(rec["ok_V_eq_base"]),
                             int(rec["n6_W_eq_base"]), int(rec["n6_V_eq_base"]),
                             int(rec["n6_differs"]), rec["var_E2n6_n_nan_W"]))

    # ---------------------------------------------------------------- G2 普查
    census = []
    cen_ns = [16, 64]
    for fam, fam_cn, must_bite in fams:
        for n in cen_ns:
            for seed in seeds:
                A = N.FAMS[fam](n, seed)
                uplo = 0
                rec = dict(fam=fam, n=n, seed=seed, uplo=uplo)
                got = {}
                for v in CENSUS_VARIANTS:
                    W, V, err = N.run(exes[v], A, uplo)
                    got[v] = (W, V)
                    rec[v] = parse_census(err)
                    if v == "var_basec":
                        rec["_steps"] = parse_steps(err)
                # 探针中性对照：带探针的变体与不带探针的同源变体必须**位模式全等**
                for vc, vp in [("var_basec", "var_base"), ("var_E2c", "var_E2ok")]:
                    Wp, Vp, _ = N.run(exes[vp], A, uplo)
                    eqw, neqw, _, _ = cmp_bits(got[vc][0], Wp)
                    eqv, neqv, _, _ = cmp_bits(got[vc][1], Vp)
                    rec[vc + "_neutral"] = dict(W_eq=eqw, V_eq=eqv, W_neq=neqw, V_neq=neqv)
                census.append(rec)
                cb = rec.get("var_basec") or {}
                ce = rec.get("var_E2c") or {}
                print("[CEN] %-16s n=%-3d seed=%-9d base: R0(-0)=%s mat(-0)=%s tail(-0)=%s | "
                      "E2: R0(-0)=%s mat(-0)=%s tail(-0)=%s xn(NaN)=%s mkz_disagree=%s"
                      % (fam, n, seed, cb.get("R0(-0)"), cb.get("mat(-0)"), cb.get("tail(-0)"),
                         ce.get("R0(-0)"), ce.get("mat(-0)"), ce.get("tail(-0)"),
                         ce.get("xn(NaN)"), ce.get("mkz_disagree")))

    # ---------------------------------------------------------------- 判决
    bite_cells = [c for c in cells if c["must_bite"]]
    ok_ok = [c for c in cells if c["ok_W_eq_base"] and c["ok_V_eq_base"]]
    ok_bad = [c for c in cells if not (c["ok_W_eq_base"] and c["ok_V_eq_base"])]
    n6_bit = [c for c in bite_cells if c["n6_differs"]]
    n6_miss = [c for c in bite_cells if not c["n6_differs"]]
    by_fam = {}
    for c in cells:
        d = by_fam.setdefault(c["fam"], dict(n=0, n6_diff=0, ok_eq=0, ok_pass=0, base_pass=0,
                                             n6_finite=0))
        d["n"] += 1
        d["n6_diff"] += int(c["n6_differs"])
        d["ok_eq"] += int(c["ok_W_eq_base"] and c["ok_V_eq_base"])
        d["ok_pass"] += int(c["var_E2ok_pass"])
        d["base_pass"] += int(c["base_pass"])
        d["n6_finite"] += int(c["var_E2n6_finite"])

    verdict = dict(
        n_cells=len(cells),
        positive_all_bit_equal=(len(ok_bad) == 0),
        positive_ok_cells=len(ok_ok),
        positive_bad_cells=[dict(fam=c["fam"], n=c["n"], uplo=c["uplo"], seed=c["seed"],
                                 dW=c["var_E2ok_dW"], dV=c["var_E2ok_dV"]) for c in ok_bad],
        n6_bite_required_cells=len(bite_cells),
        n6_bite_hit=len(n6_bit),
        n6_bite_missed=len(n6_miss),
        n6_verdict=("有分辨力" if len(n6_bit) == len(bite_cells) and bite_cells
                    else ("部分有分辨力" if n6_bit else "无分辨力")),
        by_fam=by_fam,
    )

    res = dict(meta=dict(
        when=time.strftime("%Y-%m-%dT%H:%M:%S"),
        src_md5="b86cd8ebb3b0f99c0c34ebd1340d87e1",
        var_md5={v: N.md5f(HERE / v / "linalg_eigh.cpp") for v in VARIANTS + CENSUS_VARIANTS},
        n=ns, uplo=uplos, seeds=seeds, fams=[f[0] for f in fams],
        gxx="g++ (MinGW-W64) 15.2.0 -std=c++17 -O2",
        elapsed_s=round(time.time() - t0, 1),
    ), verdict=verdict, cells=[{k: v for k, v in c.items() if not k.startswith("_")} for c in cells],
        census=[{k: v for k, v in c.items() if k != "_steps"} for c in census],
        census_steps={("%s_n%d_s%d" % (c["fam"], c["n"], c["seed"])): c.get("_steps", [])
                      for c in census})

    (HERE / "results.json").write_text(json.dumps(res, indent=1, ensure_ascii=False,
                                                  default=_jdef), encoding="utf-8")
    print("\n[VERDICT] 正向位等 = %s (%d 格全等 / %d 格不等)"
          % (verdict["positive_all_bit_equal"], verdict["positive_ok_cells"],
             len(ok_bad)))
    print("[VERDICT] N-6 = %s：必须报不等的 %d 格里 %d 格不等，%d 格没抓到"
          % (verdict["n6_verdict"], verdict["n6_bite_required_cells"],
             verdict["n6_bite_hit"], verdict["n6_bite_missed"]))
    print("[VERDICT] elapsed %.1fs" % (time.time() - t0))
    return 0 if (verdict["positive_all_bit_equal"] and verdict["n6_bite_missed"] == 0) else 1


def _jdef(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
