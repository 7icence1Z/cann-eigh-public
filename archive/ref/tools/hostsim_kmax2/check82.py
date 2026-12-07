# -*- coding: utf-8 -*-
"""w82-nof32：三项指标回归 + 与 w80-fast/w77 的耗时对比。"""
import sys, os, time, tempfile
sys.path.insert(0, r"D:\cann2026\tools\hostsim")
import judge, run as R
import numpy as np
from pathlib import Path

VD = Path(r"D:\cann2026\cann-eigh-w27\eigh\variants")
V = VD / "w82-nof32"

print("=== 三项指标回归（w82-nof32）===", flush=True)
fails = 0
for n, b in [(64, 1), (200, 2), (256, 4)]:
    for fam in ["random", "cluster", "tight", "laplacian", "scaled"]:
        for uplo in [0, 1]:
            r = judge.run_one(V, n, b, uplo, fam, 0)
            ok = r["ok"]
            fails += 0 if ok else 1
            if not ok or (uplo == 0 and fam in ("random", "scaled")):
                print(f"  n={n:<4} b={b} U={uplo} {fam:<10} "
                      f"λ坏={r['lam_bad']} Δλ={r['lam_err']:.2e} orth={r['orth']:.2e} "
                      f"recon={r['recon']:.2e} {'PASS' if ok else 'FAIL'}", flush=True)
print(f"  失败组合: {fails}", flush=True)

print("\n=== 耗时（n=200 b=2 / n=256 b=1，单位秒）===", flush=True)
for v in ["w77-safe-v2", "w80-fast", "w82-nof32"]:
    line = f"  {v:<14}"
    for n, b in [(200, 2), (256, 1)]:
        A = np.ascontiguousarray(judge.make_A(n, "random", 0, 0), dtype=np.float32)
        mf = Path(tempfile.gettempdir()) / f"t{n}.bin"
        A.tofile(mf)
        os.environ["EIGH_MATRIX_FILE"] = str(mf)
        t0 = time.time()
        ok, msg = R.build_and_run(VD / v, n, b, 0, 9, 0,
                                  Path(tempfile.gettempdir()) / f"to{n}.bin", blocks=min(b, 40))
        dt = time.time() - t0
        line += f"  n{n}b{b}={dt:6.3f}s{'(!)' if not ok else ''}"
    print(line, flush=True)
