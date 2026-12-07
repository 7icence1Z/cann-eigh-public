# -*- coding: utf-8 -*-
"""divsqrt_probe 的构建/运行/判据库。

复用（只读引用）：
  * D:\\cann2026\\ref\\research\\w571y_needrep\\hs571y.py  —— 判据、矩阵族、bits_equal
  * D:\\cann2026\\ref\\research\\w571y_needrep\\host571y.cpp —— 已把 L4 指纹降级为仅打印
  * D:\\cann2026\\ref\\tools\\hostsim_kmax2\\                —— 其余 shim（lib/ ascendc/ kernel_tiling/）

本地唯一改动：kernel_operator.h 的副本多了一个同步对计数器（patch_shim.py），
原语语义一个字节没动。
"""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHIM_LOCAL = HERE / "shim"
KMAX2 = Path(r"D:\cann2026\ref\tools\hostsim_kmax2")
POISON = HERE / "poison"
HOST = HERE / "host571y.cpp"
CACHE = HERE / ".cache"
LOGS = HERE / "logs"
GXX = r"C:\mingw64\bin\g++.exe"

sys.path.insert(0, r"D:\cann2026\ref\research\w571y_needrep")
sys.path.insert(0, r"D:\cann2026\ref\research\w571y_hostsim")
import hs571y as HS  # noqa: E402  (只借 rand_orth / a_eff / bits_equal / run / judge)


def md5f(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def build(vardir, aline=1, force=False, extra_flags=()):
    """编译一个变体。返回 (exe, log_text)。"""
    vardir = Path(vardir).resolve()
    kernel = vardir / "linalg_eigh.cpp"
    assert kernel.exists(), kernel
    kid = md5f(kernel)
    sig = hashlib.md5("|".join([
        str(kernel), kid, "aline=%d" % aline,
        md5f(HOST), md5f(SHIM_LOCAL / "kernel_operator.h"),
        "lib/matmul=%d" % int("lib/matmul" in kernel.read_text(encoding="utf-8", errors="replace")),
        "|".join(extra_flags),
    ]).encode()).hexdigest()[:12]
    bdir = CACHE / ("b_" + sig)
    bdir.mkdir(parents=True, exist_ok=True)
    exe = bdir / "k.exe"
    wrapper = bdir / "_kernel_under_test.cpp"
    wrapper.write_text("#define HS_KERNEL_PATH \"%s\"\n#define HS_EXPECT_MD5 \"%s\"\n#include \"%s\"\n"
                       % (kernel.as_posix(), kid, kernel.as_posix()), encoding="utf-8")
    host = bdir / "host571y.cpp"
    host.write_bytes(HOST.read_bytes())
    if exe.exists() and not force:
        return exe, "[cached] %s" % exe
    nocube = "lib/matmul" in kernel.read_text(encoding="utf-8", errors="replace")
    cmd = [GXX, "-O2", "-std=c++17", "-w", "-pthread", "-DHS_EXPECT_ALINE=%d" % aline]
    if nocube:
        cmd.append("-DHOSTSIM_NO_CUBE_STANDIN")
    cmd += list(extra_flags)
    # 顺序很关键：poison 在最前（L3 锁），本地 shim 其次（带计数器），kmax2 补其余
    cmd += ["-I", str(POISON), "-I", str(SHIM_LOCAL), "-I", str(KMAX2), "-I", str(vardir),
            str(host), "-o", str(exe), "-static"]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError("编译失败:\n" + " ".join(cmd) + "\n" + (r.stderr or r.stdout)[:6000])
    return exe, " ".join(cmd)


def run(exe, A, uplo=0, blocks=1, stats=False, exp=None, warm=0, reps=0):
    """跑一次 kernel。返回 (A_out, W, V, stderr)。"""
    return HS.run(exe, A, uplo=uplo, warm=warm, reps=reps, stats=stats,
                  blocks=blocks, exp=exp)


def sync_count(err):
    """从 stderr 取 [HS] SYNCCOUNT 行。"""
    for l in err.splitlines():
        if l.startswith("[HS] SYNCCOUNT"):
            d = {}
            for tok in l.split()[2:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    d[k] = int(v)
            return d
    return None


# ------------------------------------------------------------------ 判据④
ATOL = RTOL = 1e-4


def cluster_gap(n, seed, gap=2.5e-4, k=2, pos=None):
    """与 w571y_needrep/abl.py 的 cluster_gap **逐字相同**（历史基线就出自它）。"""
    import numpy as np
    rng = np.random.default_rng(seed)
    d = np.arange(n, dtype=np.float64) * (2.0 / max(n - 1, 1)) - 1.0
    p = (n // 3) if pos is None else pos
    d[p:p + k] = d[p] + gap * np.arange(k)
    Q = HS.rand_orth(n, rng)
    return (Q @ np.diag(d) @ Q.T).astype(np.float32)


def pr_sign(Ain, uplo, Vh):
    """判据④：逐列符号对齐后逐元素 isclose 命中率（全局 + 每列最小值）。"""
    import numpy as np
    U = HS.a_eff(Ain, uplo)
    w, Vref = np.linalg.eigh(U.astype(np.float64))
    Vh = np.asarray(Vh, dtype=np.float64)
    if Vh.ndim == 3:
        Vh = Vh[0]
    n = Vh.shape[0]
    Vh = Vh.reshape(n, -1)
    tot = 0
    hit = 0
    worst = 1.0
    for j in range(Vh.shape[1]):
        a = Vh[:, j]
        b = Vref[:, j]
        s = 1.0 if float(np.dot(a, b)) >= 0.0 else -1.0
        ok = np.isclose(a * s, b, atol=ATOL, rtol=RTOL)
        tot += ok.size
        hit += int(ok.sum())
        worst = min(worst, float(ok.mean()))
    return hit / tot, worst
