# -*- coding: utf-8 -*-
"""pmgs_probe.py -- W571y: PostMGSAndNormalizeColsGm 的 MGS 分支触发率实测。

四把锁（本仓硬规则 9：引号包含回落会静默跑第三方 kernel）：
  L1 同名写入：wrapper 写进按 sig 分槽的 build 目录，叫 `_kernel_under_test.cpp`
  L2 路径断言：wrapper 内容必须含本变体 kernel 的绝对 posix 路径
  L3 污染文件：SHIM 根的 `_kernel_under_test.cpp` 是 `#error`，一旦回落立刻编译失败
  L4 运行时自证：探针打印 __FILE__ + 该文件运行期重算的 FNV，与编译期 -D 注入的比
    （fnv_check() 会核对）；同时每张表旁边都印 kernel md5

命令：
  py -3 pmgs_probe.py cells    # 12 判题格 × 3 seed
  py -3 pmgs_probe.py fams     # 5 族 × n∈{16,64,200,256} × 3 seed
  py -3 pmgs_probe.py gaps     # 重度退化：gap=0/1e-7/1e-6/1e-4、A=0、A=I、全1
  py -3 pmgs_probe.py seeds    # n=256 random 30 seed（统计上界）
  py -3 pmgs_probe.py hunt     # 5 族 × 40 seed n=256，找 worstDev 的最大值
  py -3 pmgs_probe.py replay   # 落盘 pre-PostMGS 的 Q，用 numpy 独立复算判定式
  py -3 pmgs_probe.py bits     # 探针版 vs 原版 逐位一致（证探针不改输出）
  py -3 pmgs_probe.py all      # 顺序全跑
"""
import hashlib
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
SHIM = HERE
CACHE = HERE / ".cache"
CACHE.mkdir(exist_ok=True)
GXX = os.environ.get("CXX") or r"C:\mingw64\bin\g++.exe"

import k2lib as K  # noqa: E402

ORIG_MD5 = "58dcfc508c1def90dc5311b3d8998aef"
LOG = None


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    if LOG is not None:
        LOG.write(s + "\n")


# ------------------------------------------------------------------ 编译
def build(vardir: Path) -> Path:
    vardir = Path(vardir).resolve()
    kernel = vardir / "linalg_eigh.cpp"
    raw = kernel.read_bytes()
    kmd5 = hashlib.md5(raw).hexdigest()
    txt = raw.decode("utf-8", errors="replace")
    nocube = "lib/matmul" in txt
    extra = ['-DW571Y_KMD5="%s"' % kmd5]
    sig = hashlib.md5("|".join([
        str(kernel), kmd5, str(kernel.stat().st_mtime_ns),
        str((vardir / "linalg_eigh_tiling.h").stat().st_mtime_ns),
        str((vardir / "tiling_key_linalg_eigh.h").stat().st_mtime_ns),
        str((SHIM / "kernel_operator.h").stat().st_mtime_ns),
        str((SHIM / "host_main.cpp").stat().st_mtime_ns),
        "nocube=%d" % int(nocube), "|".join(extra),
    ]).encode()).hexdigest()[:12]
    bdir = CACHE / ("b_" + sig)
    bdir.mkdir(parents=True, exist_ok=True)
    exe = bdir / "k.exe"
    (bdir / "_kernel_under_test.cpp").write_text(
        '#include "%s"\n' % kernel.as_posix(), encoding="utf-8")           # L1
    (bdir / "host_main.cpp").write_bytes((SHIM / "host_main.cpp").read_bytes())
    _w = (bdir / "_kernel_under_test.cpp").read_text(encoding="utf-8")
    assert kernel.as_posix() in _w, "L2 wrapper 路径断言失败: " + _w         # L2
    poison = SHIM / "_kernel_under_test.cpp"
    assert poison.exists() and "#error" in poison.read_text(encoding="utf-8"), "L3 缺污染文件"
    if exe.exists():
        return exe
    cmd = [GXX, "-O2", "-std=c++17", "-w", "-pthread"]
    if nocube:
        cmd.append("-DHOSTSIM_NO_CUBE_STANDIN")
    cmd += extra + ["-I", str(SHIM), "-I", str(vardir),
                    str(bdir / "host_main.cpp"), "-o", str(exe), "-static"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    if r.returncode != 0:
        raise RuntimeError("编译失败(%s):\n%s" % (vardir.name, (r.stderr or r.stdout)[:4000]))
    return exe


def fnv1a_bytes(b: bytes) -> int:
    h = 1469598103934665603
    for x in b:
        h ^= x
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def fnv_check(vardir: Path, stderr_text: str) -> list:
    """L4：探针报的 fnv 必须等于本机对 __FILE__ 路径重算的 fnv。"""
    exp = "%016x" % fnv1a_bytes((vardir / "linalg_eigh.cpp").read_bytes())
    got = [ln.split("fnv=")[1].split()[0] for ln in stderr_text.splitlines()
           if "fnv=" in ln]
    return [exp, got]


# ------------------------------------------------------------------ 跑
def run(exe, A, uplo=0, blocks=1, dump=None):
    A = np.ascontiguousarray(A)
    if A.ndim == 2:
        A = A[None, :, :]
    batch, n, _ = A.shape
    d = CACHE / "_scratch"
    d.mkdir(exist_ok=True)
    matf = d / "mat.bin"
    np.ascontiguousarray(A, dtype="<f4").tofile(matf)
    out = d / ("out_%d_%d.bin" % (os.getpid(), batch))
    if out.exists():
        out.unlink()
    env = dict(os.environ)
    env["EIGH_MATRIX_FILE"] = str(matf)
    if dump is not None:
        env["W571Y_DUMP_QM"] = str(dump)
    t0 = time.time()
    r = subprocess.run([str(exe), str(n), str(batch), str(uplo), "9", "1", str(out),
                        str(blocks)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env)
    dt = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError("kernel 挂 rc=%d\n%s" % (r.returncode, (r.stderr or r.stdout)[:2000]))
    raw = out.read_bytes()
    nn, bt = struct.unpack_from("<2i", raw, 0)
    assert (nn, bt) == (n, batch), "输出头不符 %s" % ((nn, bt),)
    off = 8
    nA = n * n * batch
    Ao = np.frombuffer(raw, "<f4", nA, off).reshape(batch, n, n).copy()
    off += 4 * nA
    W = np.frombuffer(raw, "<f4", n * batch, off).reshape(batch, n).copy()
    off += 4 * n * batch
    V = np.frombuffer(raw, "<f4", nA, off).reshape(batch, n, n).copy()
    return Ao, W, V, (r.stderr or ""), dt


def probe(stderr_text):
    """把 [PMGS-PROBE] 行解析成 dict 列表。"""
    out = []
    for ln in stderr_text.splitlines():
        if ln.startswith("[PMGS-PROBE]"):
            d = {}
            for tok in ln.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    d[k] = v
            out.append(d)
    return out


def agg(pl):
    g = dict(calls=0, mgsCol=0, mgsK=0, mgsDot=0, mgsRenorm=0, normApp=0,
             gmRead=0, gmWrite=0, vNaN=0, worst=0.0, worstj=-1,
             ubcalls=0, ubmgsCol=0, ubworst=0.0, tags=[])
    for d in pl:
        t = d.get("tag", "?")
        g["tags"].append(t)
        n = int(d["n"])
        if t == "pmgs-gm":
            g["calls"] += int(d["calls"]) if "calls" in d else 1
            for k in ("mgsCol", "mgsK", "mgsDot", "mgsRenorm", "normApp",
                      "gmRead", "gmWrite", "vNaN"):
                g[k] += int(d.get(k, 0))
            w = float(d.get("worstDev", 0))
            if w > g["worst"]:
                g["worst"], g["worstj"] = w, int(d.get("j", -1))
        elif t == "pmgs-ub":
            g["ubcalls"] += 1
            g["ubmgsCol"] += int(d.get("mgsCol", 0))
            g["ubworst"] = max(g["ubworst"], float(d.get("worstDev", 0)))
    return g


def orth_of(V, n):
    out = []
    for b in range(V.shape[0]):
        Vb = V[b].astype(np.float64)
        out.append(float(np.linalg.norm(Vb.T @ Vb - np.eye(n), "fro")))
    return max(out)


def lam_of(A, W, uplo):
    """题面 o1 = max|Δλ|/(1e-4+1e-4|λ|)，用 scipy 参考。"""
    n = A.shape[-1]
    Ab = np.tril(A[0].astype(np.float64)) + np.tril(A[0].astype(np.float64), -1).T \
        if uplo == 0 else np.triu(A[0].astype(np.float64)) + np.triu(A[0].astype(np.float64), 1).T
    wref = np.linalg.eigvalsh(Ab)
    w = np.sort(W[0].astype(np.float64))
    return float(np.max(np.abs(w - wref) / (1e-4 + 1e-4 * np.abs(wref))))


def make_batch(fam, n, seed0, batch, gap=None, scale=None):
    mats, info = [], None
    for b in range(batch):
        A, info = K.fam(fam, n, seed0 + b, gap=gap, scale=scale)
        mats.append(A)
    return np.stack(mats), info


# ------------------------------------------------------------------ 12 格
CASES_12 = [(1, 16, 1, 0), (2, 64, 1, 1), (3, 256, 4, 0), (4, 15, 1, 0),
            (5, 50, 3, 0), (6, 200, 2, 1), (7, 16, 1, 1), (8, 64, 1, 0),
            (9, 256, 4, 1), (10, 15, 1, 1), (11, 50, 3, 1), (12, 200, 2, 0)]


def hdr_cells():
    say("")
    say("  tc    n  bat uplo seed | 走了哪条 PostMGS | GM版调用 MGS列 MGS_k 校正 重算 归一列 | "
        "GM读 GM写 | worst|n²-1| 余量(5e-5/dev) | orth||VtV-I||F o1(lam) | md5(探针版)")


def cmd_cells(seeds=(0, 1, 2)):
    say("=" * 132)
    say("§ 12 判题格（family=random，每格 %d 个 seed）" % len(seeds))
    hdr_cells()
    rows = []
    for (tc, n, batch, uplo) in CASES_12:
        for sd in seeds:
            A, _ = make_batch("random", n, 5000 + 100 * sd, batch)
            Ao, W, V, err, dt = run(EP, A, uplo)
            g = agg(probe(err))
            pathm = ("GM→M1DSolve2Gm→PostMGS Gm" if g["calls"] else
                     ("UB 版 PostMGS" if g["ubcalls"] else "不走 PostMGS（aLine/n2Ub 路径）"))
            o = orth_of(V, n)
            o1 = lam_of(A, W, uplo)
            margin = (5e-5 / g["worst"]) if g["worst"] > 0 else float("inf")
            say("  %2d %4d %4d %4d %4d | %-32s | %7d %5d %5d %4d %4d %5d | %6d %6d | "
                "%.3e %8.1fx | %.3e %.2e | %s"
                % (tc, n, batch, uplo, sd, pathm, g["calls"], g["mgsCol"], g["mgsK"],
                   g["mgsDot"], g["mgsRenorm"], g["normApp"], g["gmRead"], g["gmWrite"],
                   g["worst"], margin, o, o1, MD5P[:10]))
            rows.append((tc, n, uplo, sd, g, o, o1))
    return rows


# ------------------------------------------------------------------ 5 族
def cmd_fams(seeds=(0, 1, 2), ns=(16, 64, 200, 256), batch=2):
    say("")
    say("=" * 132)
    say("§ 5 个压力族 × n∈%s × batch=%d × %d seed" % (list(ns), batch, len(seeds)))
    hdr_cells()
    rows = []
    for famn in ("random", "cluster", "tight", "laplacian", "scaled"):
        for n in ns:
            for sd in seeds:
                A, info = make_batch(famn, n, 9000 + 100 * sd, batch)
                Ao, W, V, err, dt = run(EP, A, 0)
                g = agg(probe(err))
                pathm = ("GM→PostMGS Gm" if g["calls"] else
                         ("UB 版 PostMGS" if g["ubcalls"] else "不走 PostMGS"))
                o = orth_of(V, n)
                o1 = lam_of(A, W, 0)
                margin = (5e-5 / g["worst"]) if g["worst"] > 0 else float("inf")
                say("  %-9s %4d %4d %4d %4d | %-32s | %7d %5d %5d %4d %4d %5d | %6d %6d | "
                    "%.3e %8.1fx | %.3e %.2e | %s"
                    % (famn, n, batch, 0, sd, pathm, g["calls"], g["mgsCol"], g["mgsK"],
                       g["mgsDot"], g["mgsRenorm"], g["normApp"], g["gmRead"],
                       g["gmWrite"], g["worst"], margin, o, o1, MD5P[:10]))
                rows.append((famn, n, sd, g, o, o1))
    return rows


# ------------------------------------------------------------------ 退化谱
def degen(name, n, seed):
    """构造重度退化谱。gap 为**精确**的 0 时是最狠的等重根。"""
    rng = np.random.default_rng(seed)
    if name in ("A=0", "A=I", "A=ones"):
        if name == "A=0":
            return np.zeros((n, n), np.float32), "all λ=0"
        if name == "A=I":
            return np.eye(n, dtype=np.float32), "all λ=1"
        return np.ones((n, n), np.float32), "rank-1, λ=(n,0,...)"
    # cluK-gap：K 重簇，簇内间隔 gap（0 表示精确等重根）
    K, gap = {"clu2-gap0": (2, 0.0), "clu2-gap1e-7": (2, 1e-7),
              "clu2-gap1e-6": (2, 1e-6), "clu2-gap1e-4": (2, 1e-4),
              "clu4-gap0": (4, 0.0), "clu8-gap0": (8, 0.0),
              "clu16-gap0": (16, 0.0), "clu32-gap0": (32, 0.0),
              "clu64-gap0": (64, 0.0)}[name]
    d = np.arange(n, dtype=np.float64) * (2.0 / max(n - 1, 1)) - 1.0
    pos = max(0, n // 3)
    d[pos:pos + K] = d[pos] + gap * np.arange(K)
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return (Q @ np.diag(d) @ Q.T).astype(np.float32), "%d重簇 gap=%g" % (K, gap)


def cmd_gaps(n=256, seeds=(0, 1, 2), batch=2):
    say("")
    say("=" * 132)
    say("§ 退化工况 n=%d batch=%d（等重根/近重根 + 全局退化）" % (n, batch))
    hdr_cells()
    rows = []
    for name in ("clu2-gap0", "clu2-gap1e-7", "clu2-gap1e-6", "clu2-gap1e-4",
                 "clu4-gap0", "clu8-gap0", "clu16-gap0", "clu32-gap0", "clu64-gap0",
                 "A=0", "A=I", "A=ones"):
        for sd in seeds:
            mats = [degen(name, n, 777 + 13 * sd + b)[0] for b in range(batch)]
            A = np.stack(mats)
            Ao, W, V, err, dt = run(EP, A, 0)
            g = agg(probe(err))
            pathm = ("GM→PostMGS Gm" if g["calls"] else
                     ("UB 版 PostMGS" if g["ubcalls"] else "不走 PostMGS"))
            o = orth_of(V, n)
            margin = (5e-5 / g["worst"]) if g["worst"] > 0 else float("inf")
            fin = bool(np.all(np.isfinite(V)))
            say("  %-11s %4d %4d %4d %4d | %-32s | %7d %5d %5d %4d %4d %5d | %6d %6d | "
                "%.3e %8.1fx | %.3e %s | %s"
                % (name, n, batch, 0, sd, pathm, g["calls"], g["mgsCol"], g["mgsK"],
                   g["mgsDot"], g["mgsRenorm"], g["normApp"], g["gmRead"], g["gmWrite"],
                   g["worst"], margin, o, "finite" if fin else "NaN/Inf", MD5P[:10]))
            rows.append((name, sd, g, o, fin))
    return rows


# ------------------------------------------------------------------ 统计
def cmd_seeds(n=256, nseeds=30):
    say("")
    say("=" * 132)
    say("§ 统计上界：n=%d random 单矩阵 × %d seed" % (n, nseeds))
    hdr_cells()
    tot = dict(mgsCol=0, mgsK=0, mgsDot=0, worst=0.0, calls=0, normApp=0,
               gmRead=0, gmWrite=0)
    ntrig = 0
    for sd in range(nseeds):
        A, _ = make_batch("random", n, 20000 + 37 * sd, 1)
        Ao, W, V, err, dt = run(EP, A, 0)
        g = agg(probe(err))
        o = orth_of(V, n)
        o1 = lam_of(A, W, 0)
        ntrig += 1 if g["mgsCol"] else 0
        for k in ("mgsCol", "mgsK", "mgsDot", "calls", "normApp", "gmRead", "gmWrite"):
            tot[k] += g[k]
        tot["worst"] = max(tot["worst"], g["worst"])
        margin = (5e-5 / g["worst"]) if g["worst"] > 0 else float("inf")
        say("  -- %4d %4d %4d %4d | %-32s | %7d %5d %5d %4d %4d %5d | %6d %6d | "
            "%.3e %8.1fx | %.3e %.2e | %s"
            % (n, 1, 0, sd, "GM→PostMGS Gm" if g["calls"] else "-", g["calls"],
               g["mgsCol"], g["mgsK"], g["mgsDot"], g["mgsRenorm"], g["normApp"],
               g["gmRead"], g["gmWrite"], g["worst"], margin, o, o1, MD5P[:10]))
    say("  ⇒ %d 个 seed 里 MGS 触发过的矩阵数 = %d ；worst|n²-1| 全程最大 = %.3e "
        "（阈值 5e-5，余量 %.1fx）；每矩阵 GM 读均值 %.1f 写均值 %.1f"
        % (nseeds, ntrig, tot["worst"], 5e-5 / tot["worst"],
           tot["gmRead"] / nseeds, tot["gmWrite"] / nseeds))


def cmd_hunt(n=256, nseeds=40):
    say("")
    say("=" * 132)
    say("§ 找最坏：5 族 × %d seed，n=%d（每族只跑 batch=1，抓 max worstDev）" % (nseeds, n))
    hdr_cells()
    best = (0.0, None)
    for famn in ("random", "cluster", "tight", "laplacian", "scaled"):
        fmax, ftrig = 0.0, 0
        for sd in range(nseeds):
            A, _ = make_batch(famn, n, 40000 + 91 * sd, 1)
            Ao, W, V, err, dt = run(EP, A, 0)
            g = agg(probe(err))
            fmax = max(fmax, g["worst"])
            ftrig += g["mgsCol"]
            o = orth_of(V, n)
            if g["mgsCol"]:
                say("  !! %-9s seed=%d TRIGGER mgsCol=%d worstDev=%.3e orth=%.3e"
                    % (famn, sd, g["mgsCol"], g["worst"], o))
            if g["worst"] > best[0]:
                best = (g["worst"], (famn, sd, o, g["mgsCol"]))
        say("  %-9s n=%d  40seed  max|n²-1| = %.3e  余量 %.1fx  触发总数 = %d   [%s]"
            % (famn, n, fmax, 5e-5 / fmax, ftrig, MD5P[:10]))
    say("  ⇒ 全场最大 worstDev = %.3e（%s），阈值 5e-5，余量 %.1fx"
        % (best[0], best[1], 5e-5 / best[0]))


# ------------------------------------------------------------------ 全 n 扫
def cmd_allsweep(seed=5000):
    """GM 路径覆盖的每一个 n（65..256 除去 n2Ub 覆盖的 8 倍数）都实测一遍。"""
    say("")
    say("=" * 132)
    say("§ 全 n 扫：GM 路径上的每个 n（65..256，除去 n%%8==0 且 n<=200 的 n2Ub 格），"
        "batch=1，random seed=%d" % seed)
    ns = [n for n in range(65, 257) if not ((n % 8 == 0) and n <= 200)]
    say("  共 %d 个 n：%s ... %s" % (len(ns), ns[:6], ns[-4:]))
    bad = []
    worst = (0.0, None)
    gmr = []
    gwr = []
    ntrig = 0
    for n in ns:
        A, _ = make_batch("random", n, seed, 1)
        Ao, W, V, err, dt = run(EP, A, 0)
        g = agg(probe(err))
        if not g["calls"]:
            bad.append((n, "没进 PostMGS-Gm"))
            continue
        ntrig += g["mgsCol"]
        gmr.append(g["gmRead"])
        gwr.append(g["gmWrite"])
        if g["worst"] > worst[0]:
            worst = (g["worst"], n)
        o = orth_of(V, n)
        if g["mgsCol"] or n in (65, 71, 201, 239, 240, 249, 255, 256):
            say("  n=%-4d mgsCol=%d worstDev=%.3e 余量%.1fx GM读=%d GM写=%d orth=%.3e  [%s]"
                % (n, g["mgsCol"], g["worst"], 5e-5 / g["worst"], g["gmRead"],
                   g["gmWrite"], o, MD5P[:10]))
    say("  ⇒ %d 个 n 全部实测：MGS 触发总数 = %d ；全场最大 worst|n²-1| = %.3e（n=%d，"
        "余量 %.1fx）；没进函数的 n 个数 = %d %s"
        % (len(ns), ntrig, worst[0], worst[1], 5e-5 / worst[0], len(bad),
           [b[0] for b in bad][:10]))
    return ntrig



def kahan_normsq_cols(Q, n):
    """用 numpy 逐元素复算 :6439 的 Kahan 平方和（float32 逐步）。"""
    dev = np.zeros(n, dtype=np.float64)
    for j in range(n):
        s = np.float32(0.0)
        c = np.float32(0.0)
        for i in range(n):
            x = np.float32(Q[i, j])
            p = np.float32(x * x)
            y = np.float32(p - c)
            t = np.float32(s + y)
            c = np.float32(np.float32(t - s) - y)
            s = t
        v = np.float32(np.float32(s) + np.float32(c))
        dev[j] = abs(float(v) - 1.0)
    return dev


def cmd_replay(n=256, seed=5000):
    say("")
    say("=" * 132)
    say("§ 独立复算：落盘 pre-PostMGS 的 Q（:6490 入口），numpy 复算 :6495 判定式")
    dmp = CACHE / "_qm.bin"
    if dmp.exists():
        dmp.unlink()
    A, _ = make_batch("random", n, seed, 1)
    Ao, W, V, err, dt = run(EP, A, 0, dump=dmp)
    g = agg(probe(err))
    Q = np.fromfile(dmp, "<f4").reshape(-1, n, n)
    say("  落盘矩阵数 = %d ；探针报 mgsCol = %d ；kernel md5 = %s" % (Q.shape[0], g["mgsCol"], MD5P[:10]))
    tot_trig = 0
    mx = 0.0
    for b in range(Q.shape[0]):
        dev = kahan_normsq_cols(Q[b].astype(np.float32), n)
        trig = int((dev > 5e-5).sum())
        tot_trig += trig
        mx = max(mx, float(dev.max()))
        say("  b=%d  numpy 复算: #(|n²-1|>5e-5) = %d ；max dev = %.6e ；"
            "落在 >1e-6 的列 = %d"
            % (b, trig, dev.max(), int((dev > 1e-6).sum())))
    say("  ⇒ numpy 独立复算触发总数 = %d ；探针实测 = %d ；一致 = %s ；"
        "max dev = %.3e（阈值 5e-5，余量 %.1fx）"
        % (tot_trig, g["mgsCol"], tot_trig == g["mgsCol"], mx, 5e-5 / mx))


# ------------------------------------------------------------------ 逐位
def cmd_bits():
    say("")
    say("=" * 132)
    say("§ 逐位一致性：探针版 vs 原版（证明探针没改任何数值）")
    say("  原版 md5 = %s ；探针版 md5 = %s" % (MD5O, MD5P))
    for (n, batch, uplo) in ((256, 2, 0), (256, 2, 1), (200, 2, 0), (64, 2, 0), (50, 2, 0)):
        for famn in ("random", "cluster", "laplacian"):
            A, _ = make_batch(famn, n, 31337, batch)
            _, Wo, Vo, _, _ = run(EO, A, uplo)
            _, Wp, Vp, errp, _ = run(EP, A, uplo)
            sw, mw = K.bits_equal(Wo, Wp)
            sv, mv = K.bits_equal(Vo, Vp)
            g = agg(probe(errp))
            say("  n=%-4d batch=%d uplo=%d %-9s : W 逐位=%-5s V 逐位=%-5s (max|ΔV|=%.1e) "
                "mgsCol=%d worstDev=%.3e  [%s]"
                % (n, batch, uplo, famn, sw, sv, mv, g["mgsCol"], g["worst"], MD5P[:10]))


# ------------------------------------------------------------------ main
EO = None
EP = None
MD5O = None
MD5P = None


def main():
    global LOG, EO, EP, MD5O, MD5P
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    LOG = open(HERE / ("_log_%s.txt" % which), "w", encoding="utf-8")
    MD5O = hashlib.md5((HERE / "var_orig" / "linalg_eigh.cpp").read_bytes()).hexdigest()
    MD5P = hashlib.md5((HERE / "var_probe" / "linalg_eigh.cpp").read_bytes()).hexdigest()
    EO = build(HERE / "var_orig")
    EP = build(HERE / "var_probe")
    say("# W571y PostMGS MGS 分支触发率实测")
    say("# 原版 kernel md5 = %s  %s" % (MD5O, "== 题面给出的 58dcfc50... ✔" if MD5O == ORIG_MD5 else "!! 不符"))
    say("# 探针版 kernel md5 = %s （只加计数与打印，见 mkprobe.py 的 13 个锚点）" % MD5P)
    say("# 原版 exe = %s" % EO)
    say("# 探针版 exe = %s" % EP)
    # L4：先跑一次，核对 fnv
    A, _ = make_batch("random", 256, 5000, 1)
    _, _, _, err0, _ = run(EP, A, 0)
    exp, got = fnv_check(HERE / "var_probe", err0)
    say("# L4 运行时自证：期望 fnv=%s ；探针报 %s ；一致=%s"
        % (exp, got[:2], all(x == exp for x in got)))
    assert all(x == exp for x in got), "L4 失败：跑的不是 var_probe"
    cmds = {"cells": cmd_cells, "fams": cmd_fams, "gaps": cmd_gaps,
            "seeds": cmd_seeds, "hunt": cmd_hunt, "replay": cmd_replay,
            "bits": cmd_bits}
    if which == "all":
        for k in ("bits", "cells", "fams", "gaps", "seeds", "hunt", "replay"):
            cmds[k]()
    else:
        cmds[which]()
    say("")
    say("# 完。全部数字旁的 kernel md5：原版 %s / 探针版 %s" % (MD5O, MD5P))
    LOG.close()


if __name__ == "__main__":
    main()
