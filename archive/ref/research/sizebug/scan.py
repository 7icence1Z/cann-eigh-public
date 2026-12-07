#!/usr/bin/env python3
"""主扫描：n ∈ [1,512] × uplo ∈ {0,1} = 1024 格 × 3 变体（var_orig / var_FIXM / var_FIXMA）。
固定数据族 random、固定种子规则 seed = 70000+n、同一格的三个变体吃同一个 A。
blocks 按 op_host 的真规则：parWide = (64 < n <= 200) ? 40 : 20（:141-142）。
"""
import hashlib
import json
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import sb

VARIANTS = ["orig", "FIXM", "FIXMA"]
OUT = sb.HERE / "logs"
OUT.mkdir(exist_ok=True)
EXES = {}


def md5b(a):
    return hashlib.md5(np.ascontiguousarray(np.asarray(a, "<f4")).tobytes()).hexdigest()


def one(args):
    exes, n, u = args
    rec = dict(n=n, u=u, blocks=sb.blockdim(n), seed=70000 + n)
    try:
        A = sb.fam("random", n, rec["seed"])
        for tag in VARIANTS:
            t = time.time()
            W, V, err = sb.run(exes[tag], A, uplo=u, blocks=sb.blockdim(n), tag="s")
            d = rec.setdefault(tag, {})
            d["sec"] = round(time.time() - t, 2)
            if W is None:
                d.update(err=err[:300], fail=True, lam=-1, orth=-1, recon=-1,
                         lam_occ=-1, orth_occ=-1, recon_occ=-1)
                continue
            j = sb.judge(A, u, W, V)
            o = sb.occ(j)
            d.update(fin=j["fin"], lam=j["lam"], orth=j["orth"], recon=j["recon"],
                     lam_occ=o["lam"], orth_occ=o["orth"], recon_occ=o["recon"],
                     fail=sb.fail(j), ub=sb.ubtotal(err),
                     wzero=bool(np.all(W == 0.0)), vzero=bool(np.all(V == 0.0)),
                     hW=md5b(W), hV=md5b(V))
            l2 = [l for l in err.splitlines() if l.startswith("[HS] L2 md5")]
            if l2:
                d["l2"] = l2[0]
        rec["same_W_FIXM"] = rec["orig"].get("hW") == rec["FIXM"].get("hW")
        rec["same_V_FIXM"] = rec["orig"].get("hV") == rec["FIXM"].get("hV")
        rec["same_W_FIXMA"] = rec["orig"].get("hW") == rec["FIXMA"].get("hW")
        rec["same_V_FIXMA"] = rec["orig"].get("hV") == rec["FIXMA"].get("hV")
        return rec
    except Exception:
        rec["exc"] = traceback.format_exc()[:600]
        return rec


def main():
    lo, hi = 1, 512
    if len(sys.argv) > 2:
        lo, hi = int(sys.argv[1]), int(sys.argv[2])
    for tag, d in (("orig", "var_orig"), ("FIXM", "var_FIXM"), ("FIXMA", "var_FIXMA")):
        EXES[tag] = str(sb.build(sb.HERE / d, host="mt", aline=1))
    print("exes", json.dumps(EXES), flush=True)
    cells = [(EXES, n, u) for n in range(lo, hi + 1) for u in (0, 1)]
    t0 = time.time()
    res = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i, r in enumerate(ex.map(one, cells, chunksize=4)):
            res.append(r)
            if (i + 1) % 64 == 0:
                print("  %d/%d  %.0fs" % (i + 1, len(cells), time.time() - t0), flush=True)
    res.sort(key=lambda r: (r["n"], r["u"]))
    (OUT / ("scan_%d_%d.json" % (lo, hi))).write_text(json.dumps(res, indent=1), encoding="utf-8")
    bad = [r for r in res if any(r.get(t, {}).get("fail") for t in VARIANTS)]
    print("cells=%d elapsed=%.0fs fail_any=%d" % (len(res), time.time() - t0, len(bad)))
    for tag in VARIANTS:
        f = [r for r in res if r.get(tag, {}).get("fail")]
        print("  %-5s FAIL=%d  n=%s" % (tag, len(f), sorted({r["n"] for r in f})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
