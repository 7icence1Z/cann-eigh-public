#!/usr/bin/env python3
"""
W571y-CORRECTNESS-AUDIT: 非确定性探针。

"随时可能被清零"只有在**同一输入、同一配置、重复跑结果不同**时才成立。
这个脚本对固定矩阵重复调用 kernel（可开多核 blocks / 并行分片 + 真 SyncAll 屏障），
把每次的 W/V 输出逐字节哈希，看：
  * 同一配置 N 次是否逐位相同（不同 = 有竞态/未初始化读 ⇒ 真"偶发"）
  * 不同 blocks（1 / 20 / 40）之间是否一致（不同只是规约次序，未必错，但要记录）

用法：
  py -3 det_check.py --n 200 --blocks 40 --reps 10
  py -3 det_check.py --n 200 --blocks 1,20,40 --reps 3
"""
import argparse
import hashlib
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.linalg as sla

HERE = Path(__file__).resolve().parent
SHIM = HERE / "hs2"
VAR = HERE / "var_6ae9416d"
CACHE = HERE / ".cache"
TOL = 1e-4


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
        "nocube",
    ]).encode()).hexdigest()[:10]
    exe = CACHE / f"det_{sig}.exe"
    if not exe.exists():
        cmd = ["g++", "-O2", "-std=c++17", "-w", "-pthread", "-DHOSTSIM_NO_CUBE_STANDIN",
               "-I", str(SHIM), "-I", str(VAR),
               str(SHIM / "host_main.cpp"), "-o", str(exe), "-static"]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print("编译失败:\n" + (r.stderr or r.stdout)[:3000])
            sys.exit(2)
    return exe


def run_once(exe, matfile, n, blocks, tmp):
    out = Path(tmp) / f"o_{blocks}_{os.getpid()}.bin"
    if out.exists():
        out.unlink()
    env = dict(os.environ)
    env["EIGH_MATRIX_FILE"] = str(matfile)
    r = subprocess.run([str(exe), str(n), "1", "0", "9", "1", str(out), str(blocks)],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    if r.returncode != 0:
        raise RuntimeError(f"blocks={blocks} rc={r.returncode}\n{(r.stderr or r.stdout)[:1200]}")
    raw = out.read_bytes()
    nn, bt = struct.unpack_from("<2i", raw, 0)
    off = 8 + 4 * nn * nn * bt
    W = np.frombuffer(raw, "<f4", nn * bt, off).copy()
    off += 4 * nn * bt
    V = np.frombuffer(raw, "<f4", nn * nn * bt, off).copy()
    return hashlib.md5(W.tobytes() + V.tobytes()).hexdigest()[:12], W, V.reshape(nn, nn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--blocks", default="40")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--fam", default="rand")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    exe = build_exe()
    tmp = tempfile.mkdtemp(prefix="det_", dir=str(CACHE))

    rng = np.random.default_rng(a.seed)
    M = rng.standard_normal((a.n, a.n))
    A = ((M + M.T) / 2.0).astype(np.float32)
    matf = Path(tmp) / "m.bin"
    A.tofile(matf)
    A64 = A.astype(np.float64)
    lam_ref = sla.eigh(A64, driver="evd")[0]
    print(f"n={a.n} exe={exe.name} reps={a.reps} blocks={a.blocks}")

    for blk in [int(x) for x in a.blocks.split(",")]:
        hashes = []
        Ws = []
        for i in range(a.reps):
            h, W, V = run_once(exe, matf, a.n, blk, tmp)
            hashes.append(h)
            Ws.append(W)
        uniq = sorted(set(hashes))
        # 正确性（取最后一次）
        fin = bool(np.all(np.isfinite(W)) and np.all(np.isfinite(V)))
        lam = float(np.max(np.abs(W.astype(np.float64) - lam_ref) / (1 + np.abs(lam_ref)))) / TOL
        orth = float(np.linalg.norm(V.astype(np.float64).T @ V.astype(np.float64) - np.eye(a.n), "fro")) / TOL
        recon = float(np.linalg.norm(A64 - (V.astype(np.float64) * W.astype(np.float64)) @ V.astype(np.float64).T, "fro")
                      / np.linalg.norm(A64, "fro")) / TOL
        Wmax = max(float(np.max(np.abs(W2 - Ws[0]))) for W2 in Ws)
        print(f"  blocks={blk:3d}  distinct_output={len(uniq):3d}/{a.reps}  "
              f"max|dW| vs rep0 = {Wmax:.3g}  occ lam/orth/recon = {lam:.3g}/{orth:.3g}/{recon:.3g} fin={fin}")
        if len(uniq) > 1:
            print(f"    ⚠ 非确定：hashes = {uniq}")


if __name__ == "__main__":
    main()
