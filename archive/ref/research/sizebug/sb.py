#!/usr/bin/env python3
"""sizebug 运行库：自建 build（可切单/多线程 host）+ 带超时的 run + 判据。"""
import hashlib
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import scipy.linalg as sla

HERE = Path(__file__).resolve().parent
SHIM = Path(r"D:\cann2026\ref\tools\hostsim_kmax2")
POISON = Path(r"D:\cann2026\ref\research\w571y_hostsim\poison")
CACHE = HERE / ".cache"
CACHE.mkdir(parents=True, exist_ok=True)
SCR = HERE / ".scratch"
SCR.mkdir(exist_ok=True)
GXX = os.environ.get("CXX") or r"C:\mingw64\bin\g++.exe"
TOL = 1e-4


def md5f(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def build(vardir, host="mt", aline=1, force_dir=None):
    vardir = Path(vardir).resolve()
    kernel = vardir / "linalg_eigh.cpp"
    assert kernel.exists(), kernel
    hostsrc = HERE / ("host_mt.cpp" if host == "mt" else "host_st.cpp")
    kid = md5f(kernel)
    nocube = "lib/matmul" in kernel.read_text(encoding="utf-8", errors="replace")
    sig = hashlib.md5("|".join([str(kernel), kid, "aline=%d" % aline, host,
                                md5f(hostsrc), "nocube=%d" % int(nocube),
                                md5f(SHIM / "kernel_operator.h")]).encode()).hexdigest()[:12]
    bdir = Path(force_dir) if force_dir else (CACHE / ("b_" + sig))
    bdir.mkdir(parents=True, exist_ok=True)
    exe = bdir / "k.exe"
    wrapper = bdir / "_kernel_under_test.cpp"
    wrapper.write_text('#define HS_KERNEL_PATH "%s"\n#define HS_EXPECT_MD5 "%s"\n#include "%s"\n'
                       % (kernel.as_posix(), kid, kernel.as_posix()), encoding="utf-8")
    back = wrapper.read_text(encoding="utf-8")
    assert 'HS_KERNEL_PATH "%s"' % kernel.as_posix() in back and kid in back
    hsloc = bdir / ("host_%s.cpp" % host)
    hsloc.write_bytes(hostsrc.read_bytes())
    if exe.exists() and exe.stat().st_mtime > max(hsloc.stat().st_mtime, wrapper.stat().st_mtime,
                                                  kernel.stat().st_mtime):
        return exe
    cmd = [GXX, "-O2", "-std=c++17", "-w", "-pthread", "-DHS_EXPECT_ALINE=%d" % aline,
           "-I", str(POISON), "-I", str(SHIM), "-I", str(vardir),
           str(hsloc), "-o", str(exe), "-static"]
    if nocube:
        cmd.insert(6, "-DHOSTSIM_NO_CUBE_STANDIN")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError("编译失败(%s):\n%s" % (vardir.name, (r.stderr or r.stdout)[:4000]))
    return exe


def run(exe, A, uplo=0, blocks=1, timeout=1800, tag=""):
    """返回 (W, V, err)。A: (n,n)。"""
    A = np.ascontiguousarray(A, dtype="<f4")
    n = A.shape[0]
    pid = os.getpid()
    matf = SCR / ("m_%d_%d_%s.bin" % (pid, n, tag))
    matf.write_bytes(A.tobytes())
    out = SCR / ("o_%d_%d_%s.bin" % (pid, n, tag))
    if out.exists():
        out.unlink()
    env = dict(os.environ)
    env["EIGH_MATRIX_FILE"] = str(matf)
    cmd = [str(exe), str(n), "1", str(uplo), "9", "1", str(out), str(blocks), "0", "0"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, None, "TIMEOUT"
    if r.returncode != 0:
        return None, None, "RC=%d %s" % (r.returncode, (r.stderr or "")[-400:])
    raw = out.read_bytes()
    nn, bt = struct.unpack_from("<2i", raw, 0)
    assert nn == n and bt == 1, (nn, bt, n)
    off = 8
    nA = n * n
    off += 4 * nA                       # A out (ignored)
    W = np.frombuffer(raw, "<f4", n, off).copy()
    off += 4 * n
    V = np.frombuffer(raw, "<f4", nA, off).reshape(n, n).copy()
    return W, V, (r.stderr or "")


def eff(A, uplo):
    A = np.asarray(A, np.float64)
    T = np.tril(A) if uplo == 0 else np.triu(A)
    return T + T.T - np.diag(np.diag(A))


def judge(A, uplo, W, V):
    n = A.shape[0]
    Ae = eff(A, uplo)
    lam = sla.eigh(Ae, driver="ev", eigvals_only=True)
    w = np.asarray(W, np.float64)
    v = np.asarray(V, np.float64)
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(v))):
        return dict(fin=False, lam=np.inf, orth=np.inf, recon=np.inf)
    l = float(np.max(np.abs(w - lam) / (1.0 + np.abs(lam))))
    o = float(np.linalg.norm(v.T @ v - np.eye(n), "fro"))
    R = Ae - (v * w) @ v.T
    den = np.linalg.norm(Ae, "fro")
    rc = float(np.linalg.norm(R, "fro") / (den if den > 0 else 1.0))
    return dict(fin=True, lam=l, orth=o, recon=rc)


def occ(j):
    return dict(lam=j["lam"] / TOL, orth=j["orth"] / TOL, recon=j["recon"] / TOL)


def fail(j):
    if not j["fin"]:
        return True
    o = occ(j)
    return o["lam"] > 1 or o["orth"] > 1 or o["recon"] > 1


def hsfields(err, prefix):
    for l in err.splitlines():
        if l.startswith(prefix):
            d = {}
            for f in l.split():
                if "=" in f:
                    k, v = f.split("=", 1)
                    try:
                        d[k] = int(v)
                    except ValueError:
                        d[k] = v
            return d
    return {}


def ubtotal(err):
    for l in err.splitlines():
        if l.startswith("[HS] UB total"):
            return int(l.split("=")[1].split("B")[0].strip())
    return -1


def fam(name, n, seed):
    rng = np.random.default_rng(seed)
    if name == "random":
        M = rng.standard_normal((n, n))
        return ((M + M.T) / 2.0).astype(np.float32)
    raise SystemExit(name)


def bits_equal(x, y):
    a = np.ascontiguousarray(np.asarray(x, "<f4")).view(np.uint32)
    b = np.ascontiguousarray(np.asarray(y, "<f4")).view(np.uint32)
    same = bool(a.shape == b.shape and np.array_equal(a, b))
    d = np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64))
    return same, (float(np.max(d)) if d.size else 0.0)


def blockdim(n):
    """op_host: parWide = (n > 64 && n <= 200) ? 40 : 20"""
    return 40 if (64 < n <= 200) else 20
