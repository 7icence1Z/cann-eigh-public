#!/usr/bin/env python3
"""
W571y-CORRECTNESS-AUDIT: 同种子正面对拍 —— 本 kernel vs LAPACK float32 (ssyev)。

问题：大尺度谱（x1e3）上 λ 超容差，是 fp32 的固有上限，还是本 kernel 特有？
做法：**同一个矩阵**同时喂给两者，比较 occ1 = max|dl|/(1+|l|)/1e-4。
"""
import argparse
import hashlib
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.linalg as sla

HERE = Path(__file__).resolve().parent
SHIM = HERE / "hs2"
VAR = HERE / "var_6ae9416d"
CACHE = HERE / ".cache"
TOL = 1e-4


def get_exe():
    mt = lambda p: p.stat().st_mtime_ns if p.exists() else 0
    sig = hashlib.md5("|".join([
        str(VAR / "linalg_eigh.cpp"), str(mt(VAR / "linalg_eigh.cpp")),
        str(mt(VAR / "linalg_eigh_tiling.h")), str(mt(VAR / "tiling_key_linalg_eigh.h")),
        str(mt(SHIM / "kernel_operator.h")), str(mt(SHIM / "host_main.cpp")), "nocube",
    ]).encode()).hexdigest()[:10]
    exe = CACHE / f"det_{sig}.exe"
    assert exe.exists(), "先跑 det_check.py 生成 exe"
    return exe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--scale", type=float, default=1.0e3)
    ap.add_argument("--seeds", type=int, default=12)
    a = ap.parse_args()
    exe = get_exe()
    tmp = tempfile.mkdtemp(prefix="h2h_", dir=str(CACHE))
    print(f"n={a.n} scale={a.scale:g}   occ1 = max|dl|/(1+|l|)/1e-4   (>1 = 该格判 0)")
    print(f"{'seed':>4} {'kernel':>10} {'LAPACK-f32':>11}  {'verdict'}")
    nk = nl = 0
    for sd in range(a.seeds):
        rng = np.random.default_rng(sd)
        M = rng.standard_normal((a.n, a.n))
        A = ((M + M.T) / 2.0 * a.scale).astype(np.float32)
        f = Path(tmp) / "m.bin"
        A.tofile(f)
        out = Path(tmp) / "o.bin"
        if out.exists():
            out.unlink()
        env = dict(os.environ)
        env["EIGH_MATRIX_FILE"] = str(f)
        r = subprocess.run([str(exe), str(a.n), "1", "0", "9", "1", str(out), "20"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        assert r.returncode == 0, (r.stderr or r.stdout)[:800]
        raw = out.read_bytes()
        nn, bt = struct.unpack_from("<2i", raw, 0)
        assert int(nn) == a.n and int(bt) == 1, f"输出头不符: nn={nn} bt={bt}"
        off = 8 + 4 * nn * nn * bt
        Wk = np.frombuffer(raw, "<f4", nn * bt, off).astype(np.float64)
        lam64 = sla.eigh(A.astype(np.float64), driver="evd")[0]
        Wl = sla.eigh(A, driver="evd")[0].astype(np.float64)   # LAPACK 全 fp32
        ok_ = np.max(np.abs(Wk - lam64) / (1 + np.abs(lam64))) / TOL
        ol_ = np.max(np.abs(Wl - lam64) / (1 + np.abs(lam64))) / TOL
        nk += ok_ > 1
        nl += ol_ > 1
        print(f"{sd:4d} {ok_:10.4g} {ol_:11.4g}  {'kernel FAIL' if ok_ > 1 else ''}"
              f"{'  (LAPACK also)' if ol_ > 1 else ''}")
    print(f"\n失败数：kernel {nk}/{a.seeds}   LAPACK-fp32 {nl}/{a.seeds}")


if __name__ == "__main__":
    main()
