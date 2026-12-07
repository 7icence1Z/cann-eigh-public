#!/usr/bin/env python3
"""
W571y-CORRECTNESS-AUDIT: 对 linalg_eigh.cpp（SID 6ae9416d, md5 58dcfc50...）的正确性协议对抗扫描。

对每条协议造针对性数据，用 hostsim 把 kernel 原样跑在 PC 上，与 fp64 scipy 对拍：

  fam=rand        一般随机对称（基线）
  fam=diag2       对角阵，特征值是 2 的负幂网格（dyadic） —— 打 Sturm 递推里 0/0 的可能
  fam=blkdiag     连续块对角（三对角化后 e 精确为 0） —— 同样打 0/0，且是完全合法的输入
  fam=zero        A == 0（全部特征值相等，Gershgorin 区间退化）
  fam=eye         单位阵（重特征值）
  fam=clu2        **2 元素簇**（gap 从 1e-2 扫到 1e-7 相对谱宽）—— 打 kmax<3 不走 MGS 的洞
  fam=clu3/clu4   3/4 元素簇 —— 走一次 MGS 的情况
  fam=scaled      谱宽 x1e3 / x1e-3（打尺度）
  fam=uplo        只在一个三角里放真数据、另一个三角放垃圾 —— 打 UPLO 镜像

判定口径（题面三条，score_mode=1：12 格全过才得分）：
  lam_err = max |Δλ| / (1+|λ_ref|)          <= 1e-4
  orth    = ||V^T V - I||_F                 <= 1e-4
  recon   = ||A_eff - V Λ V^T||_F / ||A_eff||_F <= 1e-4
  fin     = 输出全有限（NaN/Inf = 硬失败）

用法：
  py -3 scan_adv.py --n 64 --fam clu2 --seeds 200
  py -3 scan_adv.py --n 50,64 --fam all --seeds 100
"""
import argparse
import os
import struct
import subprocess
import sys
import hashlib
from pathlib import Path

import numpy as np
import scipy.linalg as sla

HERE = Path(__file__).resolve().parent
SHIM = HERE / "hs2"
VAR = HERE / "var_6ae9416d"
CACHE = HERE / ".cache"
CACHE.mkdir(exist_ok=True)

TOL = 1e-4


def gxx():
    return os.environ.get("CXX") or "g++"


def build_exe():
    kernel = VAR / "linalg_eigh.cpp"
    wrapper = SHIM / "_kernel_under_test.cpp"
    wrapper.write_text('#include "%s"\n' % kernel.as_posix(), encoding="utf-8")
    mt = lambda p: p.stat().st_mtime_ns if p.exists() else 0
    sig = hashlib.md5("|".join([
        str(kernel.resolve()), str(mt(kernel)),
        str(mt(VAR / "linalg_eigh_tiling.h")),
        str(mt(VAR / "tiling_key_linalg_eigh.h")),
        str(mt(SHIM / "kernel_operator.h")),
        str(mt(SHIM / "host_main.cpp")),
    ]).encode()).hexdigest()[:10]
    exe = CACHE / f"adv_{sig}.exe"
    nocube = "lib/matmul" in kernel.read_text(encoding="utf-8", errors="replace")
    if not exe.exists():
        cmd = [gxx(), "-O2", "-std=c++17", "-w", "-pthread"]
        if nocube:
            cmd.append("-DHOSTSIM_NO_CUBE_STANDIN")   # 与 run.py 的判定同源
        cmd += ["-I", str(SHIM), "-I", str(VAR),
                str(SHIM / "host_main.cpp"), "-o", str(exe), "-static"]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print("编译失败:\n" + (r.stderr or r.stdout)[:4000])
            sys.exit(2)
    return exe


_TMP = None


def _tmpdir():
    """每个进程独立的 scratch 目录 —— 否则并行跑两个扫描会互相覆盖矩阵/输出文件。"""
    global _TMP
    if _TMP is None:
        import tempfile
        _TMP = Path(tempfile.mkdtemp(prefix="adv_", dir=str(CACHE)))
    return _TMP


def run_kernel(exe, A, uplo):
    n = A.shape[0]
    matf = _tmpdir() / "adv_mat.bin"
    A.astype("<f4").tofile(matf)
    out = _tmpdir() / "adv_out.bin"
    if out.exists():
        out.unlink()
    env = dict(os.environ)
    env["EIGH_MATRIX_FILE"] = str(matf)
    r = subprocess.run([str(exe), str(n), "1", str(uplo), "9", "1", str(out), "1"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    if r.returncode != 0:
        raise RuntimeError("kernel 跑挂: rc=%d\n%s" % (r.returncode, (r.stderr or r.stdout)[:1500]))
    raw = out.read_bytes()
    if len(raw) < 8 + 4 * n * n * 2 + 4 * n:
        raise RuntimeError("输出文件不全（%d B）—— 可能被并行任务覆盖" % len(raw))
    nn, bt = struct.unpack_from("<2i", raw, 0)
    assert nn == n and bt == 1, f"输出头部不符 n={nn} bt={bt}（期望 {n}/1）"
    off = 8
    nA = nn * nn * bt
    Ao = np.frombuffer(raw, "<f4", nA, off).reshape(bt, nn, nn).copy()
    off += 4 * nA
    W = np.frombuffer(raw, "<f4", nn * bt, off).reshape(bt, nn).copy()
    off += 4 * nn * bt
    V = np.frombuffer(raw, "<f4", nA, off).reshape(bt, nn, nn).copy()
    return Ao[0], W[0], V[0]


def judge(A_in, uplo, W, V):
    """A_in = 原始输入（只有可信三角有效）。返回三条判据的 occ。"""
    n = A_in.shape[0]
    A = A_in.astype(np.float64)
    if uplo == 0:      # 读下三角
        L = np.tril(A)
        A_eff = L + L.T - np.diag(np.diag(A))
    else:              # 读上三角
        U = np.triu(A)
        A_eff = U + U.T - np.diag(np.diag(A))
    lam_ref = sla.eigh(A_eff, driver="evd")[0]
    fin = bool(np.all(np.isfinite(W)) and np.all(np.isfinite(V)))
    if not fin:
        return dict(fin=False, lam=np.inf, orth=np.inf, recon=np.inf, lam_ref=lam_ref)
    d = np.abs(W.astype(np.float64) - lam_ref) / (1.0 + np.abs(lam_ref))
    lam_err = float(np.max(d))
    Vd = V.astype(np.float64)
    orth = float(np.linalg.norm(Vd.T @ Vd - np.eye(n), "fro"))
    R = A_eff - (Vd * W.astype(np.float64)) @ Vd.T
    den = np.linalg.norm(A_eff, "fro")
    recon = float(np.linalg.norm(R, "fro") / (den if den > 0 else 1.0))
    return dict(fin=True, lam=lam_err, orth=orth, recon=recon, lam_ref=lam_ref)


def rand_orth(n, rng):
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return Q


def make(fam, n, seed):
    """返回 (A float32, uplo, 描述字符串)。"""
    rng = np.random.default_rng(seed)
    GAP = float(os.environ.get("ADV_GAP", "0"))
    if fam == "rand":
        M = rng.standard_normal((n, n))
        A = (M + M.T) / 2.0
        return A.astype(np.float32), 0, "random sym"
    if fam == "diag2":
        # 特征值落在 2 的负幂网格上（dyadic）：二分中点也在这张网格上 ⇒ 有机会精确命中
        k = rng.integers(-6, 5, size=n)
        d = np.array([2.0 ** int(t) for t in k], dtype=np.float64)
        d = np.sort(d)
        A = np.diag(d)
        return A.astype(np.float32), 0, "dyadic diagonal"
    if fam == "blkdiag":
        # 连续块对角：三对角化后块边界处的 e 精确为 0（完全合法的输入）
        nb = int(rng.integers(2, 5))
        cuts = np.sort(rng.choice(np.arange(2, n - 1), size=nb - 1, replace=False))
        edges = np.concatenate([[0], cuts, [n]])
        A = np.zeros((n, n))
        for b in range(len(edges) - 1):
            i, j = edges[b], edges[b + 1]
            m = j - i
            M = rng.standard_normal((m, m))
            A[i:j, i:j] = (M + M.T) / 2.0
        return A.astype(np.float32), 0, f"blockdiag nb={nb}"
    if fam == "zero":
        return np.zeros((n, n)), 0, "A=0"
    if fam == "eye":
        return np.eye(n), 0, "I"
    if fam in ("clu2", "clu3", "clu4"):
        k = int(fam[-1])
        gap = GAP if GAP > 0 else float(10.0 ** (-rng.integers(2, 8)))     # 1e-2 .. 1e-7 相对谱宽
        d = np.empty(n)
        base = np.arange(n, dtype=np.float64) * ((0 if n < 3 else 1.0) / max(n - 1, 1) * 2.0) - 1.0
        # 造一个 k 元素簇：挑一个位置，把 k 个特征值压到 gap 以内
        d[:] = base
        pos = int(rng.integers(0, n - k + 1))
        c = base[pos]
        d[pos:pos + k] = c + gap * np.arange(k)
        Q = rand_orth(n, rng)
        A = Q @ np.diag(d) @ Q.T
        return A.astype(np.float32), 0, f"{fam} gap={gap:.0e}"
    if fam == "tomid":
        # 定向打 Sturm 递推里的 0/0：造一个**对角**阵（三对角化后 e 精确为 0），
        # 让二分中点精确等于某个 d_i。构造：d = {0} ∪ {k/64 : k=1..62} ∪ {1}（n=64）。
        #   Gershgorin 括号 = [0,1]，探针 P[t] = (t+0.5)/64，
        #   λ_32 = 0.5 = 32/64 落在 [P31=(31.5)/64, P32=(32.5)/64]，
        #   该括号的**第一个中点**恰好 = (31.5+32.5)/2/64 = 32/64 = 0.5 = d_32（fp32 精确）
        #   ⇒ piv_32 = 0，下一行 0/piv_32 = 0/0。
        assert n == 64, "tomid 只按 n=64 构造"
        d = np.concatenate([[0.0], np.arange(1, 63) / 64.0, [1.0]])
        return np.diag(np.sort(d)).astype(np.float32), 0, "deterministic 0-pivot"
    if fam == "tomid2":
        # 同上，但用块对角更"自然"的形式：两个连续块，块内随机，
        # 其中一个块的谱与另一块有一对精确相等的特征值（块边界 e 精确为 0）
        assert n % 2 == 0
        m = n // 2
        rng2 = np.random.default_rng(seed + 999)
        M1 = rng2.standard_normal((m, m))
        A1 = (M1 + M1.T) / 2.0
        M2 = rng2.standard_normal((m, m))
        A2 = (M2 + M2.T) / 2.0
        A = np.zeros((n, n))
        A[:m, :m] = A1
        A[m:, m:] = A2
        return A.astype(np.float32), 0, "two contiguous blocks"
    if fam == "scaled":
        _s = float(os.environ.get("ADV_SCALE", "0"))
        s = _s if _s > 0 else (1.0e3 if rng.integers(0, 2) else 1.0e-3)
        M = rng.standard_normal((n, n))
        A = (M + M.T) / 2.0 * s
        return A.astype(np.float32), 0, f"random sym x{s:.0e}"
    if fam == "uplo":
        M = rng.standard_normal((n, n))
        S = (M + M.T) / 2.0
        u = int(rng.integers(0, 2))
        A = np.zeros((n, n))
        if u == 0:
            A = np.tril(S).copy()
            tri = np.triu(np.full((n, n), np.nan), 1)      # 垃圾三角
            A = np.where(np.isnan(tri), rng.standard_normal((n, n)) * 10.0, A)
        else:
            A = np.triu(S).copy()
            tri = np.tril(np.full((n, n), np.nan), -1)
            A = np.where(np.isnan(tri), rng.standard_normal((n, n)) * 10.0, A)
        return A.astype(np.float32), u, f"uplo={u} junk-tri"
    raise SystemExit("unknown fam " + fam)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default="64")
    ap.add_argument("--fam", default="rand")
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--uplo", type=int, default=-1, help="-1 = 用 fam 自带的")
    ap.add_argument("--detail", action="store_true", help="打印每个失败 seed 的明细")
    a = ap.parse_args()
    ns = [int(x) for x in a.n.split(",")]
    fams = ["rand", "diag2", "blkdiag", "zero", "eye", "clu2", "clu3", "clu4", "scaled", "uplo"] \
        if a.fam == "all" else a.fam.split(",")
    exe = build_exe()
    print(f"exe = {exe.name}")
    print(f"{'fam':10s} {'n':>4s} {'info':18s} | {'lam occ':>9s} {'orth occ':>9s} {'recon occ':>9s} | "
          f"{'fail':>5s} {'NaN':>4s}  worst")
    grand = []
    for fam in fams:
        for n in ns:
            fails = nans = 0
            worst = None
            for s in range(a.seeds):
                A, u, info = make(fam, n, s)
                if a.uplo >= 0:
                    u = a.uplo
                try:
                    _, W, V = run_kernel(exe, A, u)
                    r = judge(A, u, W, V)
                except Exception as e:
                    print(f"  !! {fam} n={n} seed={s} 运行异常: {e}")
                    fails += 1
                    continue
                o1, o2, o3 = r["lam"] / TOL, r["orth"] / TOL, r["recon"] / TOL
                bad = (not r["fin"]) or max(o1, o2, o3) > 1.0
                if not r["fin"]:
                    nans += 1
                if bad:
                    fails += 1
                    if worst is None or max(o1, o2, o3) > worst[0]:
                        worst = (max(o1, o2, o3), s, o1, o2, o3, info)
                else:
                    m = max(o1, o2, o3)
                    if worst is None or m > worst[0]:
                        worst = (m, s, o1, o2, o3, info)
                if a.detail and (bad or a.detail):
                    dd = ""
                    if r["fin"]:
                        i = int(np.argmax(np.abs(W.astype(np.float64) - r["lam_ref"]) / (1 + np.abs(r["lam_ref"]))))
                        dd = f" lam[{i}]={W[i]:.8g} ref={r['lam_ref'][i]:.8g} d={abs(W[i]-r['lam_ref'][i]):.3g}"
                    print(f"    [{'BAD ' if bad else 'ok  '}] seed={s:3d} {info:16s} "
                          f"occ={o1:9.3g}/{o2:9.3g}/{o3:9.3g} fin={r['fin']}{dd}")
            o1, o2, o3 = (worst[2], worst[3], worst[4]) if worst else (0, 0, 0)
            print(f"{fam:10s} {n:4d} {(worst[5] if worst else ''):18s} | {o1:9.3g} {o2:9.3g} {o3:9.3g} | "
                  f"{fails:5d} {nans:4d}  seed={worst[1] if worst else -1}")
            grand.append((fam, n, fails, nans, o1, o2, o3))
    print("\n=== 汇总 ===")
    nf = sum(g[2] for g in grand)
    print(f"总格子 = {len(grand)}，失败格子 = {sum(1 for g in grand if g[2] > 0)}，失败 seed 总数 = {nf}，NaN 次数 = {sum(g[3] for g in grand)}")
    for g in grand:
        if g[2] > 0:
            print(f"  FAIL {g[0]} n={g[1]}：{g[2]} seed 失败（其中 NaN {g[3]}），occ = {g[4]:.3g}/{g[5]:.3g}/{g[6]:.3g}")


if __name__ == "__main__":
    main()
