#!/usr/bin/env python3
"""NRI 插桩驱动：跑 n=16/50/64/200 收集 [NRI] 分支统计 + [HS] EST/TIMING。"""
import sys, hashlib, json
from pathlib import Path
# 用本目录的 hs571y.py 副本（旁路掉按 367KB 内核族标定的 L4 运行期指纹）
import hs571y as HS
import numpy as np

HERE = Path(__file__).resolve().parent


def md5f(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def go(var, n, warm=20, reps=60, uplo=0, fam="random", seed=12345, gap=None, aline=1):
    vd = HERE / var
    exe = HS.build(vd, aline)
    A = HS.fam(fam, n, seed, gap=gap)
    exp = ((vd / "linalg_eigh.cpp").as_posix(), md5f(vd / "linalg_eigh.cpp"))
    Ao, W, V, err = HS.run(exe, A, uplo=uplo, warm=warm, reps=reps, exp=exp)
    j = HS.judge(A, uplo, W, V)
    o = HS.occ(j)
    est = HS.est(err)
    t = HS.median_us(err)
    nri = [l for l in err.splitlines() if l.startswith("[NRI]")]
    return dict(var=var, n=n, fam=fam, est=est, med_us=t,
                lam=o.get("lam"), orth=o.get("orth"), recon=o.get("recon"),
                nri=nri, err_tail=err.splitlines()[-6:])


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "inst"
    out = []
    if mode == "inst":
        for n in (15, 16, 50, 64, 200, 256):
            r = go("var_inst", n, warm=0, reps=0)
            print("=" * 78)
            print("n=%d  est=%s  med_us=%.1f  occ lam=%.3f orth=%.3f recon=%.3f"
                  % (n, r["est"].get("est"), r["med_us"], r["lam"], r["orth"], r["recon"]))
            for l in r["nri"]:
                print("   " + l)
            out.append(r)
    elif mode == "time":
        for var in ("var_base",):
            for n in (15, 16, 50, 64, 200, 256):
                r = go(var, n, warm=40, reps=120)
                print("%-12s n=%-4d est=%-10s med_us=%8.2f occ lam=%.3f orth=%.3f recon=%.3f"
                      % (var, n, r["est"].get("est"), r["med_us"], r["lam"], r["orth"], r["recon"]))
    elif mode == "abl":
        for var in ("var_base", "var_nr0", "var_sturmoff", "var_copyoff"):
            for n in (16, 50, 64, 200):
                try:
                    r = go(var, n, warm=40, reps=120)
                    print("%-14s n=%-4d est=%-10s vecOps=%-9s med_us=%8.2f occ lam=%.3f orth=%.3f recon=%.3f"
                          % (var, n, r["est"].get("est"), r["est"].get("vecOps"), r["med_us"],
                             r["lam"], r["orth"], r["recon"]))
                except Exception as e:
                    print("%-14s n=%-4d FAIL %s" % (var, n, str(e)[:200]))
    else:
        print("modes: inst | time | abl")
