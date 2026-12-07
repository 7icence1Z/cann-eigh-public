# -*- coding: utf-8 -*-
"""one.py -- 单点对拍：任意几个变体在同一 (n,batch,uplo,mode) 上跑，逐字节比 base。

用法：
  python one.py base pitchT pitch --n 256 --batch 4 --uplo 0 --mode 0
"""
import argparse
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, r"D:\cann2026\ref\tools\hostsim_c255")
sys.path.insert(0, r"D:\cann2026\ref\tools\acc_reconcile")
import run as R  # noqa: E402

HERE = Path(__file__).resolve().parent

ap = argparse.ArgumentParser()
ap.add_argument("variants", nargs="+")
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--batch", type=int, default=1)
ap.add_argument("--uplo", type=int, default=0)
ap.add_argument("--mode", type=int, default=0)
ap.add_argument("--seed", type=int, default=12345)
a = ap.parse_args()

tmp = Path(tempfile.gettempdir()) / "w571y_one.bin"
res = {}
for v in a.variants:
    d = HERE / ("var_" + v)
    md5 = hashlib.md5((d / "linalg_eigh.cpp").read_bytes()).hexdigest().upper()
    ok, msg = R.build_and_run(d, a.n, a.batch, a.uplo, a.mode, a.seed, tmp)
    if not ok:
        print("%-10s md5=%s 运行失败: %s" % (v, md5, msg.splitlines()[0][:200]))
        continue
    n2, b2, A, W, V = R.load_out(tmp)
    pr_raw, pr_sign, lam_err, orth, recon, fin, worst = R.score(A, W, V, n2, b2)
    res[v] = dict(md5=md5, W=W.copy(), V=V.copy(), pr_sign=pr_sign,
                  lam_err=lam_err, orth=orth, recon=recon)
    print("%-10s md5=%s pr_sign=%.5f lam=%.2e orth=%.2e recon=%.2e"
          % (v, md5, pr_sign, lam_err, orth, recon))

if a.variants[0] in res:
    refn = a.variants[0]
    b = res[refn]
    for v, r in res.items():
        if v == refn:
            continue
        dW = float(np.max(np.abs(r["W"].astype(np.float64) - b["W"].astype(np.float64))))
        dV = float(np.max(np.abs(r["V"].astype(np.float64) - b["V"].astype(np.float64))))
        sameW = r["W"].tobytes() == b["W"].tobytes()
        sameV = r["V"].tobytes() == b["V"].tobytes()
        nbad = int((~np.isclose(r["V"], b["V"], rtol=0, atol=0)).sum())
        print("  %-10s vs base: max|dlam|=%.3e %s | max|dV|=%.3e %s | 不同元素 %d/%d"
              % (v, dW, "bit-same" if sameW else "BITDIFF", dV,
                 "bit-same" if sameV else "BITDIFF", nbad, r["V"].size))
