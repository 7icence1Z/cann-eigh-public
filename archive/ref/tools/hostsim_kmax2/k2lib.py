#!/usr/bin/env python3
"""kmax==2 修法验证用的 hostsim 驱动库（W571y_KMAX2_FIX_VERIFY）。

只做四件事：
  build(vardir)                  -> 编译出 PC 可执行（按源码 md5 签名缓存，绝不串味）
  run(exe, A, uplo, stats)       -> 把 n*n float32 喂进 kernel（mode 9），取回 A_out/W/V
  judge(A, uplo, W, V)           -> 三条题面判据的 occ = 实测/门限
  kmax_of(W)                     -> 用 kernel 自己输出的 λ 复算 M1DInvitKmax（:4000）

约定：所有中间文件都落在本目录（CACHE），一个进程一个 scratch 子目录。
"""
import hashlib
import os
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import scipy.linalg as sla

HERE = Path(__file__).resolve().parent
SHIM = HERE
CACHE = HERE / ".cache"
CACHE.mkdir(exist_ok=True)
TOL = 1e-4          # 题面门限：lam / orth / recon 全部 <= 1e-4
GXX = os.environ.get("CXX") or r"C:\mingw64\bin\g++.exe"


def _mt(p):
    return p.stat().st_mtime_ns if p.exists() else 0


def build(vardir):
    vardir = Path(vardir).resolve()
    kernel = vardir / "linalg_eigh.cpp"
    txt = kernel.read_text(encoding="utf-8", errors="replace")
    nocube = "lib/matmul" in txt
    sig = hashlib.md5("|".join([
        str(kernel), hashlib.md5(kernel.read_bytes()).hexdigest(),
        str(_mt(vardir / "linalg_eigh_tiling.h")),
        str(_mt(vardir / "tiling_key_linalg_eigh.h")),
        str(_mt(SHIM / "kernel_operator.h")),
        str(_mt(SHIM / "host_main.cpp")),
        "nocube=%d" % int(nocube),
    ]).encode()).hexdigest()[:12]
    bdir = CACHE / ("b_" + sig)
    bdir.mkdir(parents=True, exist_ok=True)
    exe = bdir / "k.exe"
    if exe.exists():
        return exe
    (bdir / "_kernel_under_test.cpp").write_text(
        '#include "%s"\n' % kernel.as_posix(), encoding="utf-8")
    hm = (bdir / "host_main.cpp")
    hm.write_bytes((SHIM / "host_main.cpp").read_bytes())
    # ★ 陷阱（本次踩过）：host_main.cpp 用**引号**包含 `_kernel_under_test.cpp`，
    #   引号包含先查**包含者所在目录**。所以 wrapper 必须叫这个名字并落在 bdir 里，
    #   否则会静默落回 SHIM 目录下那份别人的 wrapper（里面写死的是另一个变体的
    #   绝对路径）⇒ 编出来的是别的 kernel，而 md5 签名还显示是自己的。
    #   签名校验：wrapper 里的路径必须等于本次 variant 的 kernel。
    _w = (bdir / "_kernel_under_test.cpp").read_text(encoding="utf-8")
    assert kernel.as_posix() in _w, _w
    cmd = [GXX, "-O2", "-std=c++17", "-w", "-pthread"]
    if nocube:
        cmd.append("-DHOSTSIM_NO_CUBE_STANDIN")
    cmd += ["-I", str(SHIM), "-I", str(vardir), str(hm), "-o", str(exe), "-static"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError("编译失败:\n" + (r.stderr or r.stdout)[:4000])
    return exe


_TMP = None


def _tmpdir():
    global _TMP
    if _TMP is None:
        _TMP = Path(tempfile.mkdtemp(prefix="k2_", dir=str(CACHE)))
    return _TMP


def run(exe, A, uplo=0, stats=False, blocks=1):
    """A: (n,n) 或 (batch,n,n) float32/float64。返回 (A_out, W, V, stderr_text)。"""
    A = np.ascontiguousarray(A)
    if A.ndim == 2:
        A = A[None, :, :]
    batch, n, _ = A.shape
    d = _tmpdir()
    matf = d / "mat.bin"
    np.ascontiguousarray(A, dtype="<f4").tofile(matf)
    out = d / "out.bin"
    if out.exists():
        out.unlink()
    env = dict(os.environ)
    env["EIGH_MATRIX_FILE"] = str(matf)
    if stats:
        env["EIGH_PHASE_STATS"] = "1"
    r = subprocess.run([str(exe), str(n), str(batch), str(uplo), "9", "1", str(out),
                        str(blocks)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    if r.returncode != 0:
        raise RuntimeError("kernel 挂: rc=%d\n%s" % (r.returncode, (r.stderr or r.stdout)[:2000]))
    raw = out.read_bytes()
    nn, bt = struct.unpack_from("<2i", raw, 0)
    assert nn == n and bt == batch, f"输出头不符 {nn}/{bt} != {n}/{batch}"
    off = 8
    nA = n * n * batch
    Ao = np.frombuffer(raw, "<f4", nA, off).reshape(batch, n, n).copy()
    off += 4 * nA
    W = np.frombuffer(raw, "<f4", n * batch, off).reshape(batch, n).copy()
    off += 4 * n * batch
    V = np.frombuffer(raw, "<f4", nA, off).reshape(batch, n, n).copy()
    return Ao, W, V, (r.stderr or "")


def parse_stats(stderr_text):
    """从 EIGH_PHASE_STATS 的 [PHASE] 行里取向量语句条数。

    行格式：`[PHASE] <name> <vecOps> <vecElems> <est> <ubget> <ubset> <gmget> <gmset> <est%>`
    TOTAL 行只有 `[PHASE] TOTAL <est>`（前三列是空字符串，被 split 掉）⇒ 单独处理。
    本 kernel 没有任何 HsPhase 调用 ⇒ 所有计数都落在 phase 0 一行里，TOTAL.est 就是它。
    返回 dict(vec_ops=各 phase 求和, vec_elems=求和, est=TOTAL 的加权估计)。
    """
    vo = ve = 0
    est = 0
    rows = {}
    for line in stderr_text.splitlines():
        if not line.startswith("[PHASE]"):
            continue
        f = line.split()
        if len(f) < 3:
            continue
        if f[1] == "TOTAL":
            try:
                est = int(f[-2])
            except ValueError:
                est = 0
            continue
        # 行尾固定 8 个数字：vecOps vecElems est ubget ubset gmget gmset "est%"
        if len(f) < 9:
            continue
        try:
            a, b = int(f[-8]), int(f[-7])
        except ValueError:
            continue
        rows[" ".join(f[1:-8])] = dict(vec_ops=a, vec_elems=b)
        vo += a; ve += b
    return dict(vec_ops=vo, vec_elems=ve, est=est, rows=rows)


def a_eff(Ain, uplo):
    A = np.asarray(Ain, dtype=np.float64)
    if uplo == 0:
        L = np.tril(A)
        return L + L.T - np.diag(np.diag(A))
    U = np.triu(A)
    return U + U.T - np.diag(np.diag(A))


def judge(Ain, uplo, W1, V1):
    n = np.asarray(Ain).shape[-1]
    Ae = a_eff(Ain, uplo)
    lam_ref = sla.eigh(Ae, driver="evd")[0]
    W = np.asarray(W1, dtype=np.float64).ravel()
    V = np.asarray(V1, dtype=np.float64)
    fin = bool(np.all(np.isfinite(W)) and np.all(np.isfinite(V)))
    if not fin:
        return dict(fin=False, lam=np.inf, orth=np.inf, recon=np.inf)
    lam = float(np.max(np.abs(W - lam_ref) / (1.0 + np.abs(lam_ref))))
    orth = float(np.linalg.norm(V.T @ V - np.eye(n), "fro"))
    R = Ae - (V * W) @ V.T
    den = np.linalg.norm(Ae, "fro")
    recon = float(np.linalg.norm(R, "fro") / (den if den > 0 else 1.0))
    return dict(fin=True, lam=lam, orth=orth, recon=recon)


def kmax_of(W, eps=1.0e-3):
    """复算 M1DInvitKmax(:4000)：相邻间隔 < eps*谱宽 的最长连续段长度。"""
    w = np.asarray(W, dtype=np.float64).ravel()
    n = w.size
    if n < 2:
        return 1, []
    width = w[-1] - w[0]
    if not width > 0:
        width = 1.0
    tol = eps * width
    kmax, runc = 1, 1
    runs = []
    for i in range(1, n):
        if (w[i] - w[i - 1]) < tol:
            runc += 1
        else:
            runs.append(runc); runc = 1
        kmax = max(kmax, runc)
    runs.append(runc)
    return kmax, [r for r in runs if r >= 2]


def bits_equal(x, y):
    """逐位比较两个 float32 数组；返回 (same, maxabs)。"""
    a = np.ascontiguousarray(np.asarray(x, dtype="<f4")).view(np.uint32)
    b = np.ascontiguousarray(np.asarray(y, dtype="<f4")).view(np.uint32)
    same = bool(a.shape == b.shape and np.array_equal(a, b))
    xf = np.asarray(x, dtype=np.float64); yf = np.asarray(y, dtype=np.float64)
    d = np.abs(xf - yf)
    maxabs = float(np.nanmax(d)) if d.size else 0.0
    return same, maxabs


# ---------------------------------------------------------------- 矩阵族
def rand_orth(n, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return Q


def fam(name, n, seed, gap=None, scale=None):
    """5 个谱族（与任务书一致）+ 2 个对照族。返回 (A float32, 说明)。
    random / cluster / tight / laplacian / scaled  —— 12 格等价数据用的 5 族
    rand2 / clu2                                  —— 复现 & 失败率用的对照
    """
    rng = np.random.default_rng(seed)
    if name == "random":
        M = rng.standard_normal((n, n))
        return ((M + M.T) / 2.0).astype(np.float32), "random sym"
    if name == "cluster":
        # 3 元素近简并簇（gap 1e-2 相对谱宽）：走 MGS（kmax==3），是既有 12 格最接近的"簇"数据
        d = np.arange(n, dtype=np.float64) * (2.0 / max(n - 1, 1)) - 1.0
        pos = max(0, n // 3)
        d[pos:pos + 3] = d[pos] + 1e-2 * np.arange(3)
        Q = rand_orth(n, rng)
        return (Q @ np.diag(d) @ Q.T).astype(np.float32), "3-cluster gap=1e-2"
    if name == "tight":
        # 谱整体压紧（宽度 x1e-2）+ 一对 1e-2 相对间隔：检验 threshold 相对性
        d = (np.arange(n, dtype=np.float64) * (2.0 / max(n - 1, 1)) - 1.0) * 1e-2
        Q = rand_orth(n, rng)
        return (Q @ np.diag(d) @ Q.T).astype(np.float32), "tight spectrum x1e-2"
    if name == "laplacian":
        # 路径图拉普拉斯 + 小噪声：真实数据里最常见的结构谱
        A = np.zeros((n, n))
        for i in range(n - 1):
            A[i, i] += 1.0; A[i + 1, i + 1] += 1.0
            A[i, i + 1] = -1.0; A[i + 1, i] = -1.0
        A += np.diag(rng.standard_normal(n) * 0.05)
        M = rng.standard_normal((n, n)) * 0.02
        A = A + (M + M.T) / 2.0
        return A.astype(np.float32), "path laplacian + noise"
    if name == "scaled":
        s = scale if scale else 1e3
        M = rng.standard_normal((n, n))
        return (((M + M.T) / 2.0) * s).astype(np.float32), "random sym x%g" % s
    if name == "rand2":
        M = rng.standard_normal((n, n))
        return ((M + M.T) / 2.0).astype(np.float32), "random sym(seed)"
    if name == "tomid":
        # 定向打 Sturm 递推里的 0/0（照抄 corr_audit/scan_adv.py:191-200）：
        # d = {0} ∪ {k/64} ∪ {1}，n=64 时 λ_32 的括号首个中点精确等于 d_32 ⇒ piv_32 = 0 ⇒ 0/0。
        assert n == 64, "tomid 只按 n=64 构造"
        d = np.concatenate([[0.0], np.arange(1, 63) / 64.0, [1.0]])
        return np.diag(np.sort(d)).astype(np.float32), "deterministic 0-pivot"
    if name == "diag2":
        k = rng.integers(-6, 5, size=n)
        d = np.sort(np.array([2.0 ** int(t) for t in k], dtype=np.float64))
        return np.diag(d).astype(np.float32), "dyadic diagonal"
    if name == "blkdiag":
        nb = int(rng.integers(2, 5))
        cuts = np.sort(rng.choice(np.arange(2, n - 1), size=nb - 1, replace=False))
        edges = np.concatenate([[0], cuts, [n]])
        A = np.zeros((n, n))
        for b in range(len(edges) - 1):
            i, j = edges[b], edges[b + 1]
            m = j - i
            M = rng.standard_normal((m, m))
            A[i:j, i:j] = (M + M.T) / 2.0
        return A.astype(np.float32), "blockdiag nb=%d" % nb
    if name == "zero":
        return np.zeros((n, n), dtype=np.float32), "A=0"
    if name == "eye":
        return np.eye(n, dtype=np.float32), "I"
    if name == "clu2":
        g = gap if gap else float(10.0 ** (-rng.integers(2, 8)))
        d = np.arange(n, dtype=np.float64) * (2.0 / max(n - 1, 1)) - 1.0
        pos = int(rng.integers(0, n - 1))
        c = d[pos]
        d[pos:pos + 2] = c + g * np.arange(2)
        Q = rand_orth(n, rng)
        return (Q @ np.diag(d) @ Q.T).astype(np.float32), "2-cluster gap=%.0e" % g
    raise SystemExit("unknown fam " + name)
