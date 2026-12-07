#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""跑 n=200 / n=256 的 hostsim，导出 (op, count) 直方图 JSON。
只读 work\ 与 ref\tools\；只写本目录。
用法:  py -3 drive_rep.py [n ...]
"""
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hs571y as HS          # noqa: E402  本目录副本，SHIM 指向插桩替身
import numpy as np           # noqa: E402

VAR = Path(r"D:\cann2026\ref\research\w571y_needrep\var_base")   # md5 b86cd8eb... 与 work\w646 同
OUT = HERE / "dist"
OUT.mkdir(exist_ok=True)


def md5f(p):
    import hashlib
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def go(n, fam="random", seed=12345, uplo=0, blocks=1, aline=1):
    exe = HS.build(VAR, aline)
    A = HS.fam(fam, n, seed)
    A = np.ascontiguousarray(A, dtype="<f4")
    matf = OUT / ("mat_%d.bin" % n)
    A.tofile(matf)
    outbin = OUT / ("out_%d.bin" % n)
    if outbin.exists():
        outbin.unlink()
    rep = OUT / ("repdist_%d.json" % n)
    if rep.exists():
        rep.unlink()
    env = dict(os.environ)
    env["EIGH_MATRIX_FILE"] = str(matf)
    env["EIGH_PHASE_STATS"] = "1"
    env["HS_REPDIST_FILE"] = str(rep)
    kid = md5f(VAR / "linalg_eigh.cpp")
    cmd = [str(exe), str(n), "1", str(uplo), "9", "1", str(outbin), str(blocks),
           "0", "0", (VAR / "linalg_eigh.cpp").as_posix(), kid]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    est = {}
    for ln in (r.stderr or "").splitlines():
        if ln.startswith("[HS] EST"):
            for f in ln.split():
                if "=" in f:
                    k, v = f.split("=", 1)
                    est[k] = int(v)
    ub = {}
    for ln in (r.stderr or "").splitlines():
        if ln.startswith("[HS] UBBUDGET"):
            for f in ln.split():
                if "=" in f:
                    k, v = f.split("=", 1)
                    try:
                        ub[k] = int(v)
                    except ValueError:
                        pass
    hist = json.loads(rep.read_text(encoding="utf-8")) if rep.exists() else None
    return dict(n=n, rc=r.returncode, est=est, ub=ub, hist=hist,
                err=(r.stderr or "")[-2500:])


if __name__ == "__main__":
    ns = [int(x) for x in sys.argv[1:]] or [200, 256]
    res = []
    for n in ns:
        d = go(n)
        print("=" * 78)
        print("n=%d rc=%d est=%s" % (d["n"], d["rc"], d["est"]))
        print("  ub=%s" % d["ub"])
        if d["hist"] is None:
            print("  !! 没有 repdist 文件；stderr 尾部：")
            print(d["err"])
        else:
            tot = sum(sum(v.values()) for v in d["hist"].values())
            print("  ops=%d  distinct=%d" % (tot, len(d["hist"])))
        res.append(d)
    (OUT / "runs.json").write_text(json.dumps(res, indent=1, ensure_ascii=False),
                                   encoding="utf-8")
    print("saved", OUT / "runs.json")
