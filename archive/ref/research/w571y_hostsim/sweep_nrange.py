#!/usr/bin/env python3
"""W571y_N_DOMAIN：n in [1,512] 全区间 hostsim 扫描（var_orig = pkg_vT 逐字节同 md5）。"""
import json, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, r'D:\cann2026\ref\research\w571y_hostsim')
import hs571y as H

OUT = H.HERE / "logs"
OUT.mkdir(exist_ok=True)

NS = list(range(1, 71)) + [72,73,80,88,96,100,104,112,120,127,128,129,136,144,150,160,
                           168,176,184,191,192,199,200,201,202,208,216,224,240,248,255,256,
                           257,260,300,384,511,512]

def blk(n):
    # host TilingFunc: parWide=(64<n<=200) ? 40 : 20
    return 40 if (n > 64 and n <= 200) else 20

def one(args):
    exe, n, fam, gap = args
    b = blk(n)
    rec = dict(n=n, blocks=b, fam=fam, gap=gap)
    try:
        A = H.fam("random", n, 70000+n) if fam == "rand" else H.fam("clu2", n, 70000+n, gap=gap)
        t0 = time.time()
        Ao, W, V, err = H.run(exe, A, uplo=0, stats=True, blocks=b)
        rec["sec"] = round(time.time()-t0, 2)
        j = H.judge(A, 0, W, V); oc = H.occ(j)
        rec.update(fin=j["fin"], lam=oc["lam"], orth=oc["orth"], recon=oc["recon"],
                   fail=(not j["fin"]) or oc["lam"] > 1 or oc["orth"] > 1 or oc["recon"] > 1)
        ub = -1
        for l in err.splitlines():
            if l.startswith("[HS] UB total"):
                ub = int(l.split("=")[1].split("B")[0])
        rec["ub"] = ub
        rec["wzero"] = bool(np.all(W == 0.0))
    except Exception:
        rec["exc"] = traceback.format_exc()[:300]
    return rec

def main():
    exe = str(H.build(H.HERE / "var_orig", 1))
    cells = [(exe, n, "rand", None) for n in NS]
    for n in (16, 50, 64, 65, 100, 128, 200, 256):
        cells.append((exe, n, "clu2", 1e-4))
    t0 = time.time(); out = []
    with ProcessPoolExecutor(max_workers=6) as ex:
        for r in ex.map(one, cells):
            out.append(r)
            tag = "EXC" if r.get("exc") else ("FAIL" if r["fail"] else "pass")
            print("n=%-4d b=%-2d %-5s %-5s ub=%-7d lam=%-9.3g orth=%-9.3g rec=%-9.3g %ss %s" %
                  (r["n"], r["blocks"], r["fam"], tag, r.get("ub", -1), r.get("lam", -1),
                   r.get("orth", -1), r.get("recon", -1), r.get("sec", -1),
                   (r.get("exc") or "")[:80]), flush=True)
    (OUT / "nrange.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    ok = [r for r in out if not r.get("exc")]
    bad = [r for r in ok if r["fail"]]
    print("cells=%d  fail=%d  elapsed=%.1fs" % (len(ok), len(bad), time.time()-t0))
    print("FAIL n:", sorted(set(r["n"] for r in bad)))
    print("EXC  n:", sorted(set(r["n"] for r in out if r.get("exc"))))
    return 0

if __name__ == "__main__":
    sys.exit(main())