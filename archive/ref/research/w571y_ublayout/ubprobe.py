#!/usr/bin/env python3
"""W571y UB-layout probe driver.

* 用本目录的 hostprobe.cpp（UB 记账 + 四把锁）编译任意变体的 linalg_eigh.cpp
* -I 链：poison(#error 包装文件) -> 本目录(shim 补丁副本 + kernel_tiling/lib) -> SHIM -> 变体
* 运行后解析 [UBPROBE] 段，给出「声明量 / 实际写入量 / 剩余量」
"""
import hashlib
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import scipy.linalg as sla

HERE = Path(__file__).resolve().parent
SHIM = Path(r"D:\cann2026\ref\tools\hostsim_kmax2")
POISON = HERE / "poison"
CACHE = HERE / ".cache"
CACHE.mkdir(exist_ok=True)
GXX = os.environ.get("CXX") or r"C:\mingw64\bin\g++.exe"


def md5f(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def build(vardir, force=False, extra=()):
    vardir = Path(vardir).resolve()
    kernel = vardir / "linalg_eigh.cpp"
    assert kernel.exists(), kernel
    kid = md5f(kernel)
    sig = hashlib.md5("|".join([str(kernel), kid, md5f(HERE / "hostprobe.cpp"), " ".join(extra),
                                md5f(HERE / "kernel_operator.h")]).encode()).hexdigest()[:12]
    bdir = CACHE / ("b_" + sig)
    bdir.mkdir(parents=True, exist_ok=True)
    exe = bdir / "p.exe"
    wrapper = bdir / "_kernel_under_test.cpp"
    wrapper.write_text('#define HS_KERNEL_PATH "%s"\n#define HS_EXPECT_MD5 "%s"\n#include "%s"\n'
                       % (kernel.as_posix(), kid, kernel.as_posix()), encoding="utf-8")
    host = bdir / "hostprobe.cpp"
    host.write_bytes((HERE / "hostprobe.cpp").read_bytes())
    back = wrapper.read_text(encoding="utf-8")
    assert 'HS_KERNEL_PATH "%s"' % kernel.as_posix() in back and kid in back, back
    if exe.exists() and not force:
        return exe, kid
    nocube = "lib/matmul" in kernel.read_text(encoding="utf-8", errors="replace")
    cmd = [GXX, "-O2", "-std=c++17", "-w", "-pthread"]
    if nocube:
        cmd.append("-DHOSTSIM_NO_CUBE_STANDIN")
    cmd += ["-I", str(POISON), "-I", str(HERE), "-I", str(SHIM), "-I", str(vardir),
            str(host), "-o", str(exe), "-static"]
    cmd += list(extra)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError("编译失败:\n" + (r.stderr or r.stdout)[:4000])
    return exe, kid


def selftest_poison():
    """锁 3 负向对照：不给包装文件 ⇒ 必须 #error 失败。"""
    d = CACHE / "selftest_poison"
    d.mkdir(parents=True, exist_ok=True)
    vardir = (HERE / "var_orig").resolve()
    host = d / "hostprobe.cpp"
    host.write_bytes((HERE / "hostprobe.cpp").read_bytes())
    for leftover in ("_kernel_under_test.cpp",):
        p = d / leftover
        if p.exists():
            p.unlink()
    cmd = [GXX, "-O2", "-std=c++17", "-w", "-pthread", "-I", str(POISON), "-I", str(HERE),
           "-I", str(SHIM), "-I", str(vardir), str(host), "-o", str(d / "p.exe"), "-static"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode == 0:
        return False, ["编译居然成功了 —— 锁 3 失效"]
    msg = (r.stderr or r.stdout)
    return ("POISON" in msg), [ln for ln in msg.splitlines() if "POISON" in ln or "error" in ln][:6]


def run(exe, n, batch, uplo=0, mode=0, seed=12345, blocks=1, out=None, env=None):
    out = out or (CACHE / "out.bin")
    e = dict(os.environ)
    e.setdefault("EIGH_PHASE_STATS", "1")
    if env:
        e.update(env)
    cmd = [str(exe), str(n), str(batch), str(uplo), str(mode), str(seed), str(out), str(blocks)]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=e)
    if r.returncode != 0:
        raise RuntimeError("运行失败 rc=%d\n%s\n%s" % (r.returncode, r.stdout[-3000:], r.stderr[-6000:]))
    raw = Path(out).read_bytes()
    nn, bb = struct.unpack("i i", raw[:8])
    off = 8
    A = np.frombuffer(raw, np.float32, nn * nn * bb, off).reshape(bb, nn, nn).copy(); off += 4 * nn * nn * bb
    W = np.frombuffer(raw, np.float32, nn * bb, off).reshape(bb, nn).copy(); off += 4 * nn * bb
    V = np.frombuffer(raw, np.float32, nn * nn * bb, off).reshape(bb, nn, nn).copy()
    return A, W, V, r.stderr


def parse_ub(stderr):
    rows = []
    tot = {}
    for ln in stderr.splitlines():
        if ln.startswith("[UBPROBE] ") and ln[10:16].strip().isdigit():
            f = ln[10:].split()
            rows.append(dict(order=int(f[0]), virt32=int(f[1]), base=f[2], elems=int(f[3]),
                             esize=int(f[4]), declared=int(f[5]), registered=int(f[6]),
                             written=int(f[7])))
        elif ln.startswith("[UBPROBE] SUM ") and "counters" in ln:
            for kv in ln.split()[3:]:
                k, v = kv.split("=")
                tot[k] = int(v)
        elif ln.startswith("[UBPROBE] LIMIT"):
            for kv in ln.split()[2:]:
                k, v = kv.split("=")
                tot[k] = int(v)
    return rows, tot


def score(A_in, W, V, uplo=0):
    """与 scipy 对拍：特征值相对误差 + 逐列符号归一后的元素匹配率。"""
    out = []
    for b in range(A_in.shape[0]):
        lam, Z = sla.eigh(A_in[b].astype(np.float64))
        wr = W[b].astype(np.float64)
        order = np.argsort(wr)
        lam_s = lam[order]
        denom = max(1.0, float(np.max(np.abs(lam))))
        lam_err = float(np.max(np.abs(wr[order] - lam_s)) / denom)
        Vc = V[b].astype(np.float64)
        Vr = Z[:, order]
        match = 0
        tot = 0
        for j in range(Vr.shape[1]):
            a = Vc[:, j]
            c = Vr[:, j]
            s = 1.0 if float(a @ c) >= 0.0 else -1.0
            match += int(np.sum(np.isclose(a, s * c, rtol=1e-3, atol=5e-3)))
            tot += a.size
        out.append((lam_err, match / tot))
    return out
