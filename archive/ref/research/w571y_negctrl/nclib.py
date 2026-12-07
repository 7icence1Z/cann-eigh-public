# -*- coding: utf-8 -*-
"""w571y_negctrl / nclib.py —— 编译 + 运行 + 判据（本目录自持缓存，只写 ref\\research 下）。

编译链与 divsqrt_probe/dvlib.py 完全同源（同一份 poison / shim / kmax2），
只把 CACHE 落到本目录，不碰任何别的目录的缓存。
"""
import hashlib
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SHIM_LOCAL = Path(r"D:\cann2026\ref\research\divsqrt_probe\shim")   # 带同步计数器的 kernel_operator.h
POISON = Path(r"D:\cann2026\ref\research\divsqrt_probe\poison")
KMAX2 = Path(r"D:\cann2026\ref\tools\hostsim_kmax2")
HOST = Path(r"D:\cann2026\ref\research\divsqrt_probe\host571y.cpp")
CACHE = HERE / ".cache"
LOGS = HERE / "logs"
GXX = r"C:\mingw64\bin\g++.exe"

sys.path.insert(0, r"D:\cann2026\ref\research\w571y_hostsim")
import hs571y as HS  # noqa: E402  (只借 bits_equal / judge / a_eff)


def md5f(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def build(vardir, aline=1, force=False):
    vardir = Path(vardir).resolve()
    kernel = vardir / "linalg_eigh.cpp"
    assert kernel.exists(), kernel
    kid = md5f(kernel)
    sig = hashlib.md5("|".join([
        str(kernel), kid, "aline=%d" % aline,
        md5f(HOST), md5f(SHIM_LOCAL / "kernel_operator.h"),
        "kmax2=%s" % md5f(KMAX2 / "kernel_operator.h"),
    ]).encode()).hexdigest()[:12]
    bdir = CACHE / ("b_" + sig)
    bdir.mkdir(parents=True, exist_ok=True)
    exe = bdir / "k.exe"
    wrapper = bdir / "_kernel_under_test.cpp"
    wrapper.write_text("#define HS_KERNEL_PATH \"%s\"\n#define HS_EXPECT_MD5 \"%s\"\n#include \"%s\"\n"
                       % (kernel.as_posix(), kid, kernel.as_posix()), encoding="utf-8")
    (bdir / "host571y.cpp").write_bytes(HOST.read_bytes())
    if exe.exists() and not force:
        return exe, "[cached]"
    cmd = [GXX, "-O2", "-std=c++17", "-w", "-pthread", "-DHS_EXPECT_ALINE=%d" % aline]
    if "lib/matmul" in kernel.read_text(encoding="utf-8", errors="replace"):
        cmd.append("-DHOSTSIM_NO_CUBE_STANDIN")
    cmd += ["-I", str(POISON), "-I", str(SHIM_LOCAL), "-I", str(KMAX2), "-I", str(vardir),
            str(bdir / "host571y.cpp"), "-o", str(exe), "-static"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError("编译失败 %s:\n%s\n%s" % (vardir.name, " ".join(cmd),
                                                    (r.stderr or r.stdout)[:6000]))
    return exe, " ".join(cmd)


def run(exe, A, uplo=0, blocks=1):
    """返回 (W, V, stderr)。W: (batch,n) / V: (batch,n,n)。blocks 固定 1（>1+SyncAll 会死锁）。"""
    assert blocks == 1, "negctrl 只用单线程 host571y；blocks>1 会永久死锁"
    return _run_full(exe, A, uplo)


def _run_full(exe, A, uplo=0):
    A = np.ascontiguousarray(A, dtype="<f4")
    if A.ndim == 2:
        A = A[None]
    batch, n, _ = A.shape
    d = CACHE / "scratch"
    d.mkdir(parents=True, exist_ok=True)
    tag = "%d_%d_%d" % (os.getpid(), n, batch)
    matf = d / ("mat_%s.bin" % tag)
    out = d / ("out_%s.bin" % tag)
    A.tofile(matf)
    if out.exists():
        out.unlink()
    env = dict(os.environ)
    env["EIGH_MATRIX_FILE"] = str(matf)
    cmd = [str(exe), str(n), str(batch), str(uplo), "9", "1", str(out), "1", "0", "0"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env)
    if r.returncode != 0:
        raise RuntimeError("kernel 挂 rc=%d: %s" % (r.returncode, (r.stderr or "")[:2000]))
    raw = out.read_bytes()
    nn, bt = struct.unpack_from("<2i", raw, 0)
    off = 8
    nA = n * n * batch
    Ao = np.frombuffer(raw, "<f4", nA, off).reshape(batch, n, n).copy(); off += 4 * nA
    W = np.frombuffer(raw, "<f4", n * batch, off).reshape(batch, n).copy(); off += 4 * n * batch
    V = np.frombuffer(raw, "<f4", nA, off).reshape(batch, n, n).copy()
    return W, V, (r.stderr or "")


def run_i32(exe, A, uplo=0):
    """强制把输出按 int32 位模式取回（float→NaN 的 payload 也保留）。"""
    W, V, err = _run_full(exe, A, uplo)
    return W, V, err


# --------------------------------------------------------------------- 家族
# 每个家族返回 (n,n) float32 **对称** 矩阵。uplo 由 kernel 侧按上/下三角取值，
# 所以这里只保证对称；两三角中一个被忽略。
def fam_diag(n, seed, k=0):
    """纯对角：对角元素含 k 个**精确 0**（⇒ 双零退化步），其余 = arange。"""
    rng = np.random.default_rng(seed)
    d = np.arange(1, n + 1, dtype=np.float64)
    if k:
        idx = rng.choice(n, size=k, replace=False)
        d[idx] = 0.0
    return np.diag(d).astype(np.float32)


def fam_laplacian(n, seed, plus_iso=0):
    """纯 1-D 路径 Laplacian（三对角 2/-1，**无噪声**）；plus_iso 个孤立顶点 ⇒ 整行整列 0。"""
    rng = np.random.default_rng(seed)
    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n - 1):
        A[i, i] += 1.0; A[i + 1, i + 1] += 1.0
        A[i, i + 1] = -1.0; A[i + 1, i] = -1.0
    if plus_iso:
        idx = rng.choice(n, size=plus_iso, replace=False)
        A[idx, :] = 0.0
        A[:, idx] = 0.0
    return A.astype(np.float32)


def fam_laplacian_noisy(n, seed):
    """hs571y.fam 的 'laplacian'（三对角 + 5% 对角噪声 + 2% 稠密噪声）—— 历史上的"laplacian 族"。"""
    return HS.fam("laplacian", n, seed).astype(np.float32)


def fam_tridiag(n, seed, off=1.0):
    """一般标量三对角：对角 arange，次对角 1.0（不做 Householder 也保带）。"""
    d = np.arange(1, n + 1, dtype=np.float64)
    A = np.diag(d) + np.diag(np.full(n - 1, float(off)), 1) + np.diag(np.full(n - 1, float(off)), -1)
    return A.astype(np.float32)


def fam_banded(n, seed, w=2):
    """带状（半带宽 w）：保带 ⇒ 尾部恒 0。"""
    rng = np.random.default_rng(seed)
    A = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        A[i, i] = 2.0 + rng.standard_normal()
        for j in range(1, w + 1):
            if i + j < n:
                v = 0.5 + 0.25 * rng.standard_normal()
                A[i, i + j] = v; A[i + j, i] = v
    return A.astype(np.float32)


def fam_iso_block(n, seed, blk=4, gap=2.5e-4):
    """簇谱（施工图 §4.2 的 cluster_gap，gap 为**簇内间距**，见 s2lib.py:62）。"""
    import numpy as _np
    return HS.fam("clu2", n, seed, gap=gap).astype(np.float32)


def fam_random(n, seed):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((n, n))
    return ((M + M.T) / 2.0).astype(np.float32)


def fam_cluster(n, seed, gap, k=2):
    """Q diag(d) Qᵀ，d 中 k 个点用**簇内间距 gap** 挤在一起（与 dvlib.cluster_gap 同源）。"""
    rng = np.random.default_rng(seed)
    d = np.arange(n, dtype=np.float64) * (2.0 / max(n - 1, 1)) - 1.0
    p = n // 3
    d[p:p + k] = d[p] + gap * np.arange(k)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (Q @ np.diag(d) @ Q.T).astype(np.float32)


def fam_neg0(n, seed):
    """稠密随机对称，但把 n*n/8 对元素**显式写成 -0.0**（两三角同写，uplo 两支都吃到）。
    用途：探针灵敏度正对照 —— 若它报 mat(-0)=0，说明计数器是死的。"""
    A = fam_random(n, seed).astype(np.float64)
    rng = np.random.default_rng(seed + 1)
    k = max(4, n * n // 8)
    idx = rng.choice(n * n, size=k, replace=False)
    for t in idx:
        i, j = divmod(int(t), n)
        A[i, j] = -0.0
        A[j, i] = -0.0
    return A.astype(np.float32)


def fam_neg0diag(n, seed):
    """对角阵，其中 n/4 个对角元**显式是 -0.0**（双零退化步，且 x0 是 -0）。"""
    rng = np.random.default_rng(seed)
    d = np.arange(1, n + 1, dtype=np.float64)
    idx = rng.choice(n, size=max(1, n // 4), replace=False)
    d[idx] = 0.0
    A = np.diag(d)
    for t in idx:
        A[t, t] = -0.0
    return A.astype(np.float32)


FAMS = {
    "diag":             lambda n, s: fam_diag(n, s, k=max(1, n // 8)),
    "diag_allzero":     lambda n, s: np.zeros((n, n), np.float32),
    "laplacian":        lambda n, s: fam_laplacian(n, s),
    "lap_iso":          lambda n, s: fam_laplacian(n, s, plus_iso=max(1, n // 8)),
    "laplacian_noisy":  lambda n, s: fam_laplacian_noisy(n, s),
    "tridiag":          lambda n, s: fam_tridiag(n, s),
    "banded2":          lambda n, s: fam_banded(n, s, w=2),
    "cluster":          lambda n, s: fam_cluster(n, s, gap=2.5e-4, k=2),
    "random":           lambda n, s: fam_random(n, s),
    "neg0_in":          lambda n, s: fam_neg0(n, s),
    "neg0_diag":        lambda n, s: fam_neg0diag(n, s),
}
