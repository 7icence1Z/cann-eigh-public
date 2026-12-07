# -*- coding: utf-8 -*-
"""k_sweep.py -- 真 kernel（pkg_vT 副本）逐 n 的判据①②③占用率扫描。

判据口径与 tools/hostsim/judge.py 一致（全在 fp64 里算）：
  occ1 = max |lam - w_ref| / (1e-4 + 1e-4|w_ref|)
  occ2 = ||V^T V - I||_F / 1e-4
  occ3 = ||A_eff - V Lam V^T||_F / (1e-4 * ||A_eff||_F)

数据来自 hostsim 的 mode（0 随机对称 / 1 强聚集 / 2 病态），与 run.py 同一套。

用法：
  py -3 k_sweep.py --variant var_orig --ns 64,96,128,160,192,200,224,256 --seeds 1 --mode 0
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("PYTHONUTF8", "1")
import run as R  # noqa: E402


def occ(A_eff, W, V, n):
    w_ref = np.linalg.eigvalsh(np.asarray(A_eff, dtype=np.float64))
    Wl = np.asarray(W, dtype=np.float64)
    Vl = np.asarray(V, dtype=np.float64)
    o1 = float(np.max(np.abs(Wl - w_ref) / (1e-4 + 1e-4 * np.abs(w_ref))))
    o2 = float(np.linalg.norm(Vl.T @ Vl - np.eye(n), "fro") / 1e-4)
    o3 = float(np.linalg.norm(np.asarray(A_eff, np.float64) - (Vl * Wl) @ Vl.T, "fro")
               / (1e-4 * np.linalg.norm(np.asarray(A_eff, np.float64), "fro")))
    return o1, o2, o3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="var_orig")
    ap.add_argument("--ns", default="64,96,128,160,192,200,224,256")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--mode", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--uplo", type=int, default=0)
    a = ap.parse_args()
    vdir = HERE / a.variant
    ns = [int(t) for t in a.ns.split(",")]
    print("# kernel=%s mode=%d batch=%d uplo=%d seeds=%d"
          % (a.variant, a.mode, a.batch, a.uplo, a.seeds))
    print("%5s %8s | %10s %10s %10s %8s" % ("n", "sec", "occ1", "occ2", "occ3", "verdict"))
    for n in ns:
        m = [0.0, 0.0, 0.0]
        t0 = time.time()
        for s in range(a.seeds):
            out = HERE / ("_k_%d_%d_%d.bin" % (n, a.mode, s))
            ok, msg = R.build_and_run(vdir, n, a.batch, a.uplo, a.mode, 12345 + s, out)
            if not ok:
                print("%5d %8s | 运行失败: %s" % (n, "-", msg[:200].replace("\n", " ")))
                break
            n2, b2, A, W, V = R.load_out(out)
            for k in range(b2):
                Aef = np.tril(A[k].astype(np.float64)) + np.tril(A[k].astype(np.float64), -1).T
                o = occ(Aef, W[k], V[k].reshape(n, n), n)
                if a.seeds > 1 and b2 == 1:
                    print("      n=%d seed=%d | %10.2e %10.2e %10.2e" % (n, 12345 + s, o[0], o[1], o[2]))
                m = [max(m[0], o[0]), max(m[1], o[1]), max(m[2], o[2])]
            out.unlink(missing_ok=True)
        else:
            bad = ",".join(t for t, v in zip(("1", "2", "3"), m) if v > 1) or "-"
            print("%5d %8.1f | %10.2e %10.2e %10.2e  %s"
                  % (n, time.time() - t0, m[0], m[1], m[2],
                     ("PASS(bad=%s)" % bad) if bad == "-" else ("FAIL(bad=%s)" % bad)))


if __name__ == "__main__":
    main()
