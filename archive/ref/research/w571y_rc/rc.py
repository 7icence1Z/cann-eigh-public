#!/usr/bin/env python3
"""W571y B2R13 root-cause harness: build pkgB1 / pkgB2 kernels with the
MULTI-THREAD hostsim driver (hostmt571y.cpp) and compare element-wise vs scipy.

Writable sandbox: D:\\cann2026\\ref\\research\\  (everything else read-only)
"""
import hashlib, os, struct, subprocess, shutil
from pathlib import Path

import numpy as np
import scipy.linalg as sla

HERE   = Path(r"D:\cann2026\ref\research\w571y_rc")
MTDRV  = HERE / "hostmt571y_rc.cpp"
SHIM   = Path(r"D:\cann2026\ref\tools\hostsim_kmax2")
POISON = Path(r"D:\cann2026\ref\research\w571y_hostsim\poison")
CACHE  = HERE / ".cache"
CACHE.mkdir(parents=True, exist_ok=True)
SCR    = CACHE / "scratch"
SCR.mkdir(exist_ok=True)
GXX    = r"C:\mingw64\bin\g++.exe"
TOL    = 1e-4

# b1  (ledger md5 b86cd8eb..) = w646\pkgB1\op_kernel   (== w649\bld\pkgB1\k)
# b2r13 (ledger md5 30ebe06a..) = w646\pkgB2R13\op_kernel  <-- THE SUBMITTED ONE
# w649\pkgB2 (=w646\pkgD1/D2, md5 eefce0bb..) is a DIFFERENT package that only
#   happens to be the same byte length; it was NOT what b2r13 submitted.
K = {
    "B1": Path(r"D:\cann2026\work\w646\pkgB1\op_kernel\linalg_eigh.cpp"),
    "R13": Path(r"D:\cann2026\work\w646\pkgB2R13\op_kernel\linalg_eigh.cpp"),
    "D1": Path(r"D:\cann2026\work\w646\pkgD1\op_kernel\linalg_eigh.cpp"),
    "B2": Path(r"D:\cann2026\work\w649\bld\pkgB2\k\linalg_eigh.cpp"),
}
VDIR = {
    "B1": Path(r"D:\cann2026\work\w646\pkgB1\op_kernel"),
    "R13": Path(r"D:\cann2026\work\w646\pkgB2R13\op_kernel"),
    "D1": Path(r"D:\cann2026\work\w646\pkgD1\op_kernel"),
    "B2": Path(r"D:\cann2026\work\w649\bld\pkgB2\k"),
}


def md5f(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def build(tag, kernel=None, vardir=None):
    """Build with the MT driver; return exe path. kernel may be an override .cpp."""
    kernel = Path(kernel or K[tag]).resolve()
    vardir = Path(vardir or VDIR[tag]).resolve()
    kid = md5f(kernel)
    sig = hashlib.md5("|".join([str(kernel), kid, md5f(MTDRV),
                                md5f(SHIM / "kernel_operator.h")]).encode()).hexdigest()[:12]
    bdir = CACHE / ("mt_" + tag + "_" + sig)
    bdir.mkdir(parents=True, exist_ok=True)
    exe = bdir / "kmt.exe"
    wrapper = bdir / "_kernel_under_test.cpp"
    wrapper.write_text('#define HS_KERNEL_PATH "%s"\n#define HS_EXPECT_MD5 "%s"\n#include "%s"\n'
                       % (kernel.as_posix(), kid, kernel.as_posix()), encoding="utf-8")
    host = bdir / "hostmt571y.cpp"
    shutil.copyfile(MTDRV, host)
    if exe.exists():
        return exe
    nocube = "lib/matmul" in kernel.read_text(encoding="utf-8", errors="replace")
    cmd = [GXX, "-O2", "-std=c++17", "-w", "-pthread", "-DHS_EXPECT_ALINE=1"]
    if nocube:
        cmd.append("-DHOSTSIM_NO_CUBE_STANDIN")
    cmd += ["-I", str(POISON), "-I", str(SHIM), "-I", str(vardir),
            str(host), "-o", str(exe), "-static"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError("compile fail [%s]:\n%s" % (tag, (r.stderr or r.stdout)[:4000]))
    return exe


def run(exe, A, uplo=0, blocks=20, tag="x"):
    """A: (n,n) or (batch,n,n). Returns (W:(batch,n), V:(batch,n,n), stderr)."""
    A = np.ascontiguousarray(np.asarray(A, dtype="<f4"))
    if A.ndim == 2:
        A = A[None]
    batch, n, _ = A.shape
    matf = SCR / ("m_%s_%d_%d_%d.bin" % (tag, os.getpid(), n, batch))
    A.tofile(matf)
    out = SCR / ("o_%s_%d_%d_%d.bin" % (tag, os.getpid(), n, batch))
    if out.exists():
        out.unlink()
    env = dict(os.environ)
    env["EIGH_MATRIX_FILE"] = str(matf)
    cmd = [str(exe), str(n), str(batch), str(uplo), "9", "1", str(out), str(blocks), "0", "0"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    if r.returncode != 0:
        raise RuntimeError("kernel fail [%s] rc=%d\n%s" % (tag, r.returncode,
                                                           (r.stderr or r.stdout)[:3000]))
    raw = out.read_bytes()
    nn, bt = struct.unpack_from("<2i", raw, 0)
    assert nn == n and bt == batch, (nn, bt, n, batch)
    nA = n * n * batch
    W = np.frombuffer(raw, "<f4", n * batch, 8 + 4 * nA).reshape(batch, n).copy()
    V = np.frombuffer(raw, "<f4", nA, 8 + 4 * nA + 4 * n * batch).reshape(batch, n, n).copy()
    return W, V, (r.stderr or "")


def a_eff(A, uplo):
    A = np.asarray(A, np.float64)
    if uplo == 0:
        L = np.tril(A); return L + L.T - np.diag(np.diag(A))
    U = np.triu(A); return U + U.T - np.diag(np.diag(A))


def ref(A, uplo):
    """fp64 reference via scipy (np.linalg goes through fp64 too but scipy is the house rule)."""
    w, v = sla.eigh(a_eff(A, uplo), driver="ev")
    return w, v


def crit(A, uplo, W1, V1):
    n = np.asarray(A).shape[-1]
    Ae = a_eff(A, uplo)
    lam_ref = sla.eigh(Ae, driver="ev", eigvals_only=True)
    W = np.asarray(W1, np.float64).ravel()[-n:]
    V = np.asarray(V1, np.float64)
    fin = bool(np.all(np.isfinite(W)) and np.all(np.isfinite(V)))
    if not fin:
        return dict(fin=False, lam=np.inf, orth=np.inf, recon=np.inf)
    lam = float(np.max(np.abs(W - lam_ref) / (1.0 + np.abs(lam_ref))))
    orth = float(np.linalg.norm(V.T @ V - np.eye(n), "fro"))
    den = np.linalg.norm(Ae, "fro")
    rec = float(np.linalg.norm(Ae - (V * W) @ V.T, "fro") / den)
    return dict(fin=True, lam=lam, orth=orth, recon=rec)


def elem_match(Vk, Wk, Vr, Wr, atol=1e-4, rtol=1e-4):
    """判题口径：逐元素 isclose(atol=1e-4, rtol=1e-4)，列符号对齐后统计。
    atol 必须非零：否则 |ref|~1e-6 的微小向量分量会把 rtol-only 判据逼爆，
    连正确实现（B1）都会被误判成 0.3% 错（实测见 §1）。"""
    Vk = np.asarray(Vk, np.float64); Vr = np.asarray(Vr, np.float64)
    sign = np.sign(np.sum(Vk * Vr, axis=0)); sign[sign == 0] = 1.0
    Vs = Vk * sign
    okV = np.isclose(Vs, Vr, rtol=rtol, atol=atol)
    okW = np.isclose(np.asarray(Wk, np.float64), np.asarray(Wr, np.float64), rtol=rtol, atol=atol)
    return okV, okW, Vs


def rowbad(okV):
    """Which rows of V are wrong (a row is bad if any entry in it is wrong)."""
    return np.where(~okV.all(axis=1))[0]


def fam(name, n, seed, gap=None):
    rng = np.random.default_rng(seed)
    if name == "random":
        M = rng.standard_normal((n, n)); return ((M + M.T) / 2.0).astype(np.float32)
    if name == "clu2":
        d = np.arange(n, dtype=np.float64) * (2.0 / max(n - 1, 1)) - 1.0
        pos = int(rng.integers(0, n - 1)); c = d[pos]
        d[pos:pos + 2] = c + gap * np.arange(2)
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        return (Q @ np.diag(d) @ Q.T).astype(np.float32)
    if name == "cluster":
        d = np.arange(n, dtype=np.float64) * (2.0 / max(n - 1, 1)) - 1.0
        pos = max(0, n // 3); d[pos:pos + 3] = d[pos] + 1e-2 * np.arange(3)
        Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
        return (Q @ np.diag(d) @ Q.T).astype(np.float32)
    raise SystemExit("fam " + name)


def batch_of(n, batch, name, seed, gap=None):
    return np.stack([fam(name, n, seed * 1000 + j, gap) for j in range(batch)])
