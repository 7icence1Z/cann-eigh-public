#!/usr/bin/env python3
"""W571y 修法 B 验证 —— hostsim 驱动库（四把锁 + 计时 + 判据）。

与 ref/tools/hostsim_kmax2/k2lib.py 的差别：
  * 用本目录的 host571y.cpp（带 L2/L4 运行期与编译期断言、计时循环）
  * 编译期额外加 -DHS_EXPECT_ALINE=<0|1>，并由 host571y.cpp 的 static_assert 校验
  * -I 链第一位是本目录的 poison/（`#error` 包装文件），build 目录的包装文件一旦落空就硬失败
  * 提供 selftest_poison()：故意不写包装文件，断言编译必然失败（锁 3 的负向对照）
"""
import hashlib
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import scipy.linalg as sla

HERE = Path(__file__).resolve().parent
SHIM = Path(r"D:\cann2026\ref\tools\hostsim_kmax2")   # kernel_operator.h / ascendc / lib（只读引用）
POISON = HERE / "poison"
CACHE = HERE / ".cache"
CACHE.mkdir(exist_ok=True)
TOL = 1e-4
GXX = os.environ.get("CXX") or r"C:\mingw64\bin\g++.exe"


def md5f(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def build(vardir, aline, force_dir=None, no_wrapper=False):
    """编译一个变体，返回 exe 路径。aline = 期望的 kSmallALine 取值（0/1）。"""
    vardir = Path(vardir).resolve()
    kernel = vardir / "linalg_eigh.cpp"
    assert kernel.exists(), kernel
    kid = md5f(kernel)
    sig = hashlib.md5("|".join([
        str(kernel), kid, "aline=%d" % aline,
        md5f(HERE / "host571y.cpp"),
        md5f(SHIM / "kernel_operator.h"),
        "nocube=%d" % int("lib/matmul" in kernel.read_text(encoding="utf-8", errors="replace")),
    ]).encode()).hexdigest()[:12]
    bdir = Path(force_dir) if force_dir else (CACHE / ("b_" + sig))
    bdir.mkdir(parents=True, exist_ok=True)
    exe = bdir / "k.exe"
    # ---- L1：包装文件必须叫 _kernel_under_test.cpp，落在包含者所在目录 ----
    wrapper = bdir / "_kernel_under_test.cpp"
    if not no_wrapper:
        wrapper.write_text(
            "#define HS_KERNEL_PATH \"%s\"\n#define HS_EXPECT_MD5 \"%s\"\n#include \"%s\"\n"
            % (kernel.as_posix(), kid, kernel.as_posix()), encoding="utf-8")
    host = bdir / "host571y.cpp"
    host.write_bytes((HERE / "host571y.cpp").read_bytes())
    if not no_wrapper:
        # ---- L2：读回包装文件，断言路径就是本变体 ----
        back = wrapper.read_text(encoding="utf-8")
        assert kernel.as_posix() in back and kid in back, back
        assert 'HS_KERNEL_PATH "%s"' % kernel.as_posix() in back, back
    if exe.exists() and not no_wrapper:
        return exe
    nocube = "lib/matmul" in kernel.read_text(encoding="utf-8", errors="replace")
    cmd = [GXX, "-O2", "-std=c++17", "-w", "-pthread", "-DHS_EXPECT_ALINE=%d" % aline]
    if nocube:
        cmd.append("-DHOSTSIM_NO_CUBE_STANDIN")
    # ---- L3：poison 先于 SHIM，落空即被 #error 接住 ----
    cmd += ["-I", str(POISON), "-I", str(SHIM), "-I", str(vardir),
            str(host), "-o", str(exe), "-static"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError("编译失败:\n" + (r.stderr or r.stdout)[:4000])
    return exe


def selftest_poison():
    """锁 3 的负向对照：不给包装文件，编译必须失败且报的是我们的 POISON。"""
    d = CACHE / "selftest_nowrapper"
    d.mkdir(parents=True, exist_ok=True)
    try:
        build(HERE / "var_orig", 1, force_dir=d, no_wrapper=True)
    except RuntimeError as e:
        msg = str(e)
        ok = "POISON" in msg
        return ok, msg.splitlines()[:12]
    return False, ["编译居然成功了 —— 锁 3 失效！"]


_TMP = None


def _tmpdir():
    global _TMP
    if _TMP is None:
        _TMP = CACHE / "scratch"
        _TMP.mkdir(exist_ok=True)
    return _TMP


def run(exe, A, uplo=0, warm=0, reps=0, stats=False, blocks=1, exp=None):
    """A: (n,n) 或 (batch,n,n)。返回 (A_out, W, V, stderr)。"""
    A = np.ascontiguousarray(A)
    if A.ndim == 2:
        A = A[None, :, :]
    batch, n, _ = A.shape
    d = _tmpdir()
    tag = "%d_%d_%d" % (os.getpid(), n, batch)
    matf = d / ("mat_%s.bin" % tag)
    np.ascontiguousarray(A, dtype="<f4").tofile(matf)
    out = d / ("out_%s.bin" % tag)
    if out.exists():
        out.unlink()
    env = dict(os.environ)
    env["EIGH_MATRIX_FILE"] = str(matf)
    if stats:
        env["EIGH_PHASE_STATS"] = "1"
    cmd = [str(exe), str(n), str(batch), str(uplo), "9", "1", str(out), str(blocks),
           str(warm), str(reps)]
    if exp is not None:
        cmd += [str(exp[0]), str(exp[1])]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    if r.returncode != 0:
        raise RuntimeError("kernel 挂: rc=%d\n%s" % (r.returncode, (r.stderr or r.stdout)[:3000]))
    raw = out.read_bytes()
    nn, bt = struct.unpack_from("<2i", raw, 0)
    assert nn == n and bt == batch, (nn, bt, n, batch)
    off = 8
    nA = n * n * batch
    Ao = np.frombuffer(raw, "<f4", nA, off).reshape(batch, n, n).copy()
    off += 4 * nA
    W = np.frombuffer(raw, "<f4", n * batch, off).reshape(batch, n).copy()
    off += 4 * n * batch
    V = np.frombuffer(raw, "<f4", nA, off).reshape(batch, n, n).copy()
    return Ao, W, V, (r.stderr or "")


def stat_lines(err):
    """抽取 [HS] 行（md5/UB/预算/计时）。"""
    return [l for l in err.splitlines() if l.startswith("[HS]")]


def median_us(err):
    for l in err.splitlines():
        if l.startswith("[HS] TIMING"):
            for f in l.split():
                if f.startswith("median_us="):
                    return float(f.split("=")[1])
    return float("nan")


def ub_budget(err):
    for l in err.splitlines():
        if l.startswith("[HS] UBBUDGET"):
            d = {}
            for f in l.split():
                if "=" in f:
                    k, v = f.split("=", 1)
                    d[k] = int(v)
            return d
    return {}


def vec_ops(err):
    return est(err).get("vecOps", 0)


def est(err):
    """[HS] EST 行：与 tools/hostsim/host_main.cpp 同口径的代价代理
    est = 2*vecOps + vecElems/64 + ubGet + ubSet + gmGet + gmSet（确定性、与机器无关）"""
    for l in err.splitlines():
        if l.startswith("[HS] EST"):
            d = {}
            for f in l.split():
                if "=" in f:
                    k, v = f.split("=", 1)
                    d[k] = int(v)
            return d
    return {}


def a_eff(Ain, uplo):
    A = np.asarray(Ain, dtype=np.float64)
    if uplo == 0:
        L = np.tril(A)
        return L + L.T - np.diag(np.diag(A))
    U = np.triu(A)
    return U + U.T - np.diag(np.diag(A))


def judge(Ain, uplo, W1, V1):
    """三条题面判据的原始测量值（occ 由调用方除 1e-4）。

    scipy 侧**显式 driver='ev'**：默认 'evr' 是 MRRR，有已知正交性缺陷（LAPACK #151）。
    """
    n = np.asarray(Ain).shape[-1]
    Ae = a_eff(Ain, uplo)
    lam_ref = sla.eigh(Ae, driver="ev", eigvals_only=True)
    W = np.asarray(W1, dtype=np.float64).ravel()
    V = np.asarray(V1, dtype=np.float64)
    if V.ndim == 3:
        assert V.shape[0] == 1, V.shape
        V = V[0]
    W = W[W.size - n:]
    fin = bool(np.all(np.isfinite(W)) and np.all(np.isfinite(V)))
    if not fin:
        return dict(fin=False, lam=np.inf, orth=np.inf, recon=np.inf)
    lam = float(np.max(np.abs(W - lam_ref) / (1.0 + np.abs(lam_ref))))
    orth = float(np.linalg.norm(V.T @ V - np.eye(n), "fro"))
    R = Ae - (V * W) @ V.T
    den = np.linalg.norm(Ae, "fro")
    recon = float(np.linalg.norm(R, "fro") / (den if den > 0 else 1.0))
    return dict(fin=True, lam=lam, orth=orth, recon=recon)


def occ(j):
    """判据占用率 = 实测 / 1e-4。任一 > 1 或非有限 ⇒ FAIL。"""
    return dict(lam=j["lam"] / TOL, orth=j["orth"] / TOL, recon=j["recon"] / TOL)


def kmax_of(W, eps=1.0e-3):
    w = np.asarray(W, dtype=np.float64).ravel()
    n = w.size
    if n < 2:
        return 1, []
    width = w[-1] - w[0]
    if not width > 0:
        width = 1.0
    tol = eps * width
    kmax, runc, runs = 1, 1, []
    for i in range(1, n):
        if (w[i] - w[i - 1]) < tol:
            runc += 1
        else:
            runs.append(runc); runc = 1
        kmax = max(kmax, runc)
    runs.append(runc)
    return kmax, [r for r in runs if r >= 2]


def bits_equal(x, y):
    a = np.ascontiguousarray(np.asarray(x, dtype="<f4")).view(np.uint32)
    b = np.ascontiguousarray(np.asarray(y, dtype="<f4")).view(np.uint32)
    same = bool(a.shape == b.shape and np.array_equal(a, b))
    d = np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64))
    return same, (float(np.nanmax(d)) if d.size else 0.0)


# ---------------------------------------------------------------- 矩阵族
def rand_orth(n, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return Q


def fam(name, n, seed, gap=None, scale=None):
    rng = np.random.default_rng(seed)
    if name == "random":
        M = rng.standard_normal((n, n))
        return ((M + M.T) / 2.0).astype(np.float32)
    if name == "cluster":
        d = np.arange(n, dtype=np.float64) * (2.0 / max(n - 1, 1)) - 1.0
        pos = max(0, n // 3)
        d[pos:pos + 3] = d[pos] + 1e-2 * np.arange(3)
        Q = rand_orth(n, rng)
        return (Q @ np.diag(d) @ Q.T).astype(np.float32)
    if name == "tight":
        d = (np.arange(n, dtype=np.float64) * (2.0 / max(n - 1, 1)) - 1.0) * 1e-2
        Q = rand_orth(n, rng)
        return (Q @ np.diag(d) @ Q.T).astype(np.float32)
    if name == "laplacian":
        A = np.zeros((n, n))
        for i in range(n - 1):
            A[i, i] += 1.0; A[i + 1, i + 1] += 1.0
            A[i, i + 1] = -1.0; A[i + 1, i] = -1.0
        A += np.diag(rng.standard_normal(n) * 0.05)
        M = rng.standard_normal((n, n)) * 0.02
        A = A + (M + M.T) / 2.0
        return A.astype(np.float32)
    if name == "scaled":
        s = scale if scale else 1e3
        M = rng.standard_normal((n, n))
        return (((M + M.T) / 2.0) * s).astype(np.float32)
    if name == "clu2":
        g = gap
        d = np.arange(n, dtype=np.float64) * (2.0 / max(n - 1, 1)) - 1.0
        pos = int(rng.integers(0, n - 1))
        c = d[pos]
        d[pos:pos + 2] = c + g * np.arange(2)
        Q = rand_orth(n, rng)
        return (Q @ np.diag(d) @ Q.T).astype(np.float32)
    raise SystemExit("unknown fam " + name)
